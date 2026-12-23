"""native/surface_tie.pt: per cell and calendar month, how ACCESS-OM2's SST follows its heat column and its SSS its salt
column (1970-1980, daily means): over 30-day changes starting in the month, the slope k of the SST change on the
change of the column-mean temperature H / (rho0 cp D), and of SSS on S_col / (rho0 D), D the cell's depth, and the
r2 of the fit. The weight w = r2 where k > 0 (0 otherwise); k bounded to [0, K_MAX]."""
import sys
import numpy as np, torch, xarray as xr
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat, native_pool as pool
L, K_MAX = 30, 20.0
grid = nat.Grid(pool.MONTHLY_PATH, pool.WEATHER_PATH, pool.RESTORE_TARGET_PATH)
with xr.open_dataset(pool.GRID_PATH) as g:
    D = g["ht"].values.ravel()[grid.ocean_cells].astype(np.float64)
has_depth = np.isfinite(D) & (D > 0)
print(f"ocean cells without a depth in the grid file: {(~has_depth).sum()} (weight 0)")
D = np.where(has_depth, D, 1.0)
N = len(D)
acc = {k: np.zeros((12, 2, N)) for k in ("n", "x", "y", "xx", "xy", "yy")}
for yr in range(1970, 1981):
    d = torch.load(f"/scratch/pawsey0364/txs156/OM2-emulator/native/year_{yr}.pt", weights_only=False, mmap=True)["daily"][:, :4].numpy()
    col = np.stack([d[:, 0] / (nat.RHO0 * nat.CP0 * D), d[:, 1] / (nat.RHO0 * D)], 1)     # (days, 2, N)
    surf = d[:, 2:4]
    x = col[L:] - col[:-L]; y = surf[L:] - surf[:-L]
    start = np.datetime64(f"{yr}-01-01") + np.arange(len(x))
    month = start.astype("datetime64[M]").astype(int) % 12
    for m in range(12):
        s = month == m
        acc["n"][m] += s.sum(); acc["x"][m] += x[s].sum(0); acc["y"][m] += y[s].sum(0)
        acc["xx"][m] += (x[s] ** 2).sum(0); acc["xy"][m] += (x[s] * y[s]).sum(0); acc["yy"][m] += (y[s] ** 2).sum(0)
    print(yr, flush=True)
n = acc["n"]
with np.errstate(all="ignore"):
    cov = acc["xy"] / n - acc["x"] * acc["y"] / n ** 2; vx = acc["xx"] / n - (acc["x"] / n) ** 2; vy = acc["yy"] / n - (acc["y"] / n) ** 2
    k = cov / vx; r2 = cov ** 2 / (vx * vy)
ok = np.isfinite(k) & np.isfinite(r2) & (k > 0) & has_depth[None, None, :]
w = np.where(ok, r2, 0.0); k = np.where(ok, np.clip(k, 0, K_MAX), 0.0)
torch.save({"k": torch.from_numpy(k).float(), "w": torch.from_numpy(w).float(), "depth": torch.from_numpy(D).float(),
            "lag_days": L, "k_max": K_MAX, "years": list(range(1970, 1981))}, "/scratch/pawsey0364/txs156/OM2-emulator/native/surface_tie.pt")
for v, name in ((0, "SST ~ heat column"), (1, "SSS ~ salt column")):
    for lo, hi, lab in ((0, 51, "D = 50 m"), (51, 200, "50-200 m"), (200, 1000, "200-1000 m"), (1000, 1e5, "> 1000 m")):
        sel = (D >= lo) & (D < hi)
        print(f"{name:18s} {lab:11s}: weight median {np.median(w[:, v, sel]):.2f}, k median {np.median(k[:, v, sel][w[:, v, sel] > 0]):.2f}")
