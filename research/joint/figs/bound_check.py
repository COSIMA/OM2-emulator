"""does ACCESS-OM2 ever break the physical bounds proposed for the columns: salt >= 0, mean temperature >= the freezing point of the mean salinity (rho0 ht column, as the emulator's units)? Every day of 8 years"""
import os, sys, numpy as np, torch, netCDF4
R = "/scratch/pawsey0364/txs156/OM2-emulator/"; sys.path.insert(0, R + "research/joint_v8"); os.chdir(R + "research/joint_v8"); os.environ["MODE"] = "eval"
import full; nat = full.nat; tm = np.flatnonzero(np.load("vbound/tmask.npy").ravel())
with netCDF4.Dataset(R + "rerun_step/output000/ocean/ocean_grid.nc") as g: ht = torch.from_numpy(np.asarray(g["ht"][:].filled(0), dtype=np.float64).ravel()[tm])
print("FREEZING_SLOPE", nat.FREEZING_SLOPE, "CP0", nat.CP0, "RHO0", nat.RHO0)
worst = []
for y in (1970, 1975, 1980, 1985, 1990, 1995, 2000, 2003):
    D = torch.load(R + f"native/ugrid/trainu_{y}.pt", map_location="cpu", weights_only=False, mmap=True)["daily"]
    H, S = D[:, 0].double(), D[:, 1].double(); m = nat.RHO0 * ht; Sm = S / m; Tm = H / (nat.CP0 * m); Tf = nat.FREEZING_SLOPE * Sm; gap = Tm - Tf
    print(y, f"salt < 0: {int((S < 0).sum())}; mean T below its freezing point: {int((gap < 0).sum())} cell-days of {gap.numel()}, by > 0.1 C {int((gap < -.1).sum())}, > 0.5 C {int((gap < -.5).sum())}; lowest {float(gap.min()):.3f} C; lowest mean T {float(Tm.min()):.2f}, salinity {float(Sm.min()):.2f}", flush=True)
    worst.append(float(gap.min()))
print("lowest margin over all", min(worst))
