import sys, torch, numpy as np, netCDF4
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
sys.path.insert(0, "/scratch/pawsey0364/txs156/OM2-emulator/research/joint_v20a")
from Experiment import native as nat
import importlib.util
spec = importlib.util.spec_from_file_location("fx", "/scratch/pawsey0364/txs156/OM2-emulator/research/joint_v20a/fast.py")
src = open(spec.origin).read(); i = src.index("def fix_tables"); j = src.index("class EtaNorm")
ns = {"torch": torch}; exec("DEPTH_CLASSES = (200.0, 1000.0)\n" + src[i:j], ns); fix = ns["fix_tables"]
saved = torch.load(nat.NATIVE_CACHE / "normalisation.pt", weights_only=False)
u = torch.load(nat.NATIVE_CACHE / "ugrid" / "normalisation_u.pt", weights_only=False)
m, v = saved["state_mean"].double().clone(), saved["state_var"].double().clone()
m[:, 4:6], v[:, 4:6] = u["state_mean"].double(), u["state_var"].double()
tm = np.flatnonzero(np.load("vbound/tmask.npy").ravel())
with netCDF4.Dataset("/scratch/pawsey0364/txs156/OM2-emulator/rerun_step/output000/ocean/ocean_grid.nc") as g:
    ht = torch.from_numpy(np.asarray(g["ht"][:].filled(0), dtype=np.float64).ravel()[tm])
    area = torch.from_numpy(np.asarray(g["area_t"][:].filled(0), dtype=np.float64).ravel()[tm])
print("shapes", m.shape, ht.shape)
fm, fv = fix(m, v, ht, area, extensive=nat.COLUMNS)
cls = torch.bucketize(ht, torch.tensor((200.0, 1000.0), dtype=torch.float64))
for k, nm in enumerate(("shelf", "slope", "deep")):
    sel = cls == k; h = ht[sel]; out = []
    for c_, name in enumerate("heat salt SST SSS u v".split()):
        mm, ss = fm[c_, sel], fv[c_, sel].sqrt()
        if c_ == 0: mm, ss = mm / h / (nat.CP0 * nat.RHO0), ss / h / (nat.CP0 * nat.RHO0)
        if c_ == 1: mm, ss = mm / h / nat.RHO0, ss / h / nat.RHO0
        out.append(f"{name} {float(mm[0]):.4g}+-{float(ss[0]):.3g}")
    # old per-cell typical std for comparison
    old = (v[0, 2, sel].clamp_min(0).sqrt()).mean()
    print(f"{nm} {int(sel.sum())} cells, area {float(area[sel].sum()/area.sum()):.3f}: " + "; ".join(out) + f" | old SST per-cell anomaly std mean {float(old):.3g}")
e = torch.load(nat.NATIVE_CACHE / "ugrid" / "normalisation_eta.pt", weights_only=False)
em, ev = fix(e["state_mean"][:, 0:1].double(), e["state_var"][:, 0:1].double(), ht, area)
for k, nm in enumerate(("shelf", "slope", "deep")):
    sel = cls == k; print(f"eta {nm}: {float(em[0, sel][0]):.3g}+-{float(ev[0, sel][0].sqrt()):.3g}")
