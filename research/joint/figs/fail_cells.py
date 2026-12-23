"""the cells where v11e-g's pool runs (epochs 7-12) most often tripped the range alarm: place, depth, ACCESS-OM2's current there, the alarm's and the CFL limit's speed"""
import os, sys, numpy as np, torch, netCDF4
R = "/scratch/pawsey0364/txs156/OM2-emulator/"; sys.path.insert(0, R + "research/joint_v11i"); os.chdir(R + "research/joint_v11i"); os.environ["MODE"] = "eval"
import full; nat = full.nat
norm = nat.Normalisation(torch.load(nat.NATIVE_CACHE / "normalisation.pt", weights_only=False))
tm = np.flatnonzero(np.load("vbound/tmask.npy").ravel())
with netCDF4.Dataset(R + "rerun_step/output000/ocean/ocean_grid.nc") as g:
    G = {k: np.ma.filled(g[k][:], np.nan) for k in ("geolat_t", "geolon_t", "ht", "area_t") if k in g.variables}
W = G["geolat_t"].shape[1]; sp = torch.load(nat.NATIVE_CACHE / "ugrid" / "cell_range_v7.pt", weights_only=False)
wd = (sp["hi"] - sp["lo"]).double(); mean, std = norm.state(torch.arange(0, 365, 30) * nat.STEPS_PER_DAY)
d = torch.load(nat.NATIVE_CACHE / "ugrid" / "trainu_1990.pt", weights_only=False, mmap=True)["daily"]
for j, i in ((258,72),(286,38),(241,117),(232,185),(273,40),(249,105),(255,89),(287,36),(107,61),(105,61)):
    n = int(np.searchsorted(tm, j * W + i)); assert tm[n] == j * W + i
    a = float(G["area_t"][j, i]); out = f"({j},{i}) {G['geolat_t'][j,i]:.1f}N {G['geolon_t'][j,i]%360:.1f}E depth {G['ht'][j,i] if 'ht' in G else -1:.0f} m, CFL limit {0.5*a**.5/nat.STEP_SECONDS:.1f} m/s"
    for v, nm in ((4, "u"), (5, "v")):
        s = float(std[:, v, n].mean()); out += f" | {nm}: 1990 max |daily| {float(d[:, v, n].abs().max()):.3f}, ACCESS range {float(wd[v, n])*s:.3f}, 10 ranges = {10*max(float(wd[v, n]),1)*s:.2f} m/s"
    print(out, flush=True)
