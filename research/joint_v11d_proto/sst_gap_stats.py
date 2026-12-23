"""how far ACCESS-OM2's SST departs from its column's mean temperature (daily means, 1970-2003), for an SST bound"""
import os, sys, numpy as np, torch, netCDF4
R = "/scratch/pawsey0364/txs156/OM2-emulator/"; sys.path.insert(0, R + "research/joint_v11c"); os.chdir(R + "research/joint_v11c"); os.environ["MODE"] = "eval"
import full; nat = full.nat; tm = np.flatnonzero(np.load("vbound/tmask.npy").ravel())
with netCDF4.Dataset(R + "rerun_step/output000/ocean/ocean_grid.nc") as g: ht = torch.from_numpy(np.asarray(g["ht"][:].filled(0), dtype=np.float64).ravel()[tm])
H, W = 300, 360; j = torch.from_numpy(tm // W)
hi = torch.full_like(ht, -1e9); lo = torch.full_like(ht, 1e9); sst_max = -1e9; sst_min = 1e9; q = []
for y in range(1970, 2004):
    D = torch.load(R + f"native/ugrid/trainu_{y}.pt", map_location="cpu", weights_only=False, mmap=True)["daily"]
    sst = D[:, 2].double(); tcol = D[:, 0].double() / (nat.CP0 * nat.RHO0 * ht); g = sst - tcol
    hi = torch.maximum(hi, g.amax(0)); lo = torch.minimum(lo, g.amin(0)); sst_max = max(sst_max, float(sst.max())); sst_min = min(sst_min, float(sst.min()))
    q.append(g[::7].flatten()[::13])
q = torch.cat(q)
print(f"SST range {sst_min:.2f}..{sst_max:.2f} C; SST - T_column: min {float(lo.min()):.2f}, max {float(hi.max()):.2f}; quantiles 0.01% {float(q.quantile(1e-4)):.2f} 1% {float(q.quantile(.01)):.2f} 50% {float(q.median()):.2f} 99% {float(q.quantile(.99)):.2f} 99.99% {float(q.quantile(1 - 1e-4)):.2f}", flush=True)
for name, m in (("Arctic (j >= 250)", j >= 250), ("Southern (j < 60)", j < 60), ("shallow <= 50 m", ht <= 50), ("all", torch.ones_like(ht, dtype=torch.bool))):
    print(f"{name}: per-cell max gap: median {float(hi[m].median()):.2f}, max {float(hi[m].max()):.2f}; per-cell min gap: median {float(lo[m].median()):.2f}, min {float(lo[m].min()):.2f}", flush=True)
torch.save({"gap_max": hi.float(), "gap_min": lo.float()}, "sst_gap_range.pt")
