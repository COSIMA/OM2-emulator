"""v20 full (2026-12-24): can the network's column transports carry the mean convergence that the prescribed part used to?
need = |dt x the cell's annual-mean column flux (ACCESS-OM2's flux climatology, heat and salt)| per step; unit = the
transport scale per cell (tendency_std x fixed std, as _ocean's cell_scale / area). Ratio = need / unit (area-weighted)"""
import sys, math, torch, numpy as np, netCDF4
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
src = open("fast.py").read(); i = src.index("def fix_tables"); j = src.index("class EtaNorm")
ns = {"torch": torch}; exec("DEPTH_CLASSES = (200.0, 1000.0)\n" + src[i:j], ns); fix = ns["fix_tables"]
saved = torch.load(nat.NATIVE_CACHE / "normalisation.pt", weights_only=False)
u = torch.load(nat.NATIVE_CACHE / "ugrid" / "normalisation_u.pt", weights_only=False)
print("keys", list(saved.keys()))
norm = nat.Normalisation({k: (saved[k].double().clone() if k in ("state_mean", "state_var") else saved[k]) for k in saved if k != "years"})
norm.state_mean[:, 4:6], norm.state_var[:, 4:6] = u["state_mean"].double(), u["state_var"].double()
tm = np.flatnonzero(np.load("vbound/tmask.npy").ravel())
with netCDF4.Dataset("/scratch/pawsey0364/txs156/OM2-emulator/rerun_step/output000/ocean/ocean_grid.nc") as g:
    ht = torch.from_numpy(np.asarray(g["ht"][:].filled(0), dtype=np.float64).ravel()[tm])
    area = torch.from_numpy(np.asarray(g["area_t"][:].filled(0), dtype=np.float64).ravel()[tm])
year = torch.arange(0, 365 * nat.STEPS_PER_DAY, 5 * nat.STEPS_PER_DAY)
fm = norm.flux(year).double().mean(0)                     # (C, N)

m_, v_ = fix(norm.state_mean, norm.state_var, ht, area, extensive=nat.COLUMNS)
old_sd = torch.maximum(norm.state_var[0].clamp_min(0).sqrt(), norm.state_std_floor)
ratio = ((old_sd / v_.sqrt().clamp_min(1e-30)) * area).sum(-1) / area.sum()
tstd = norm.tendency_std.double() * ratio
dt = nat.STEP_SECONDS
w = area / area.sum(); cls = torch.bucketize(ht, torch.tensor((200.0, 1000.0), dtype=torch.float64))
for q, (ch, name) in enumerate(zip(nat.COLUMN_FLUXES, ("heat", "salt"))):
    unit = tstd[nat.COLUMNS[q]] * v_[nat.COLUMNS[q]].sqrt()        # per cell, J/m2 or kg/m2 per step
    need = (dt * fm[ch]).abs()
    r = need / unit
    # the old prescribed part's size (the climatological column change less dt x the mean flux), from the step's tables
    print(f"{name}: tendency_std (rescaled) {float(tstd[nat.COLUMNS[q]]):.3e}; unit area-mean {float((unit * w).sum()):.3e}, "
          f"need area-mean {float((need * w).sum()):.3e}; ratio need/unit area-mean {float((r * w).sum()):.3f}, "
          f"rms {float((r * r * w).sum().sqrt()):.3f}, p99 {float(r.kthvalue(int(0.99 * r.numel()))[0]):.3f}, max {float(r.max()):.2f}")
    for k, nm in enumerate(("shelf", "slope", "deep")):
        s = cls == k; ws = w[s] / w[s].sum()
        print(f"   {nm}: ratio area-mean {float((r[s] * ws).sum()):.3f}, p99 {float(r[s].kthvalue(max(1, int(0.99 * int(s.sum())))) [0]):.3f}")
