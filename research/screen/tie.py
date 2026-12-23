"""Does ACCESS-OM2's SST follow its heat column in shallow cells? From the daily means 1971-1980 (year files): per
cell, regress the change of SST over L days on the change of the column-mean temperature H / (rho0 cp D) (and SSS on
S_col / (rho0 D)), D the cell's depth; by depth class. Slope 1 and high r2: the column is the mixed layer."""
import sys
import numpy as np, torch, xarray as xr
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat, native_pool as pool
grid = nat.Grid(pool.MONTHLY_PATH, pool.WEATHER_PATH, pool.RESTORE_TARGET_PATH)
with xr.open_dataset(pool.GRID_PATH) as g:
    D = g["ht"].values.ravel()[grid.ocean_cells]; lat = g["geolat_t"].values.ravel()[grid.ocean_cells]
RC = nat.RHO0 * nat.CP0
daily = np.concatenate([torch.load(f"/scratch/pawsey0364/txs156/OM2-emulator/native/year_{y}.pt", weights_only=False, mmap=True)["daily"][:, :4].numpy() for y in range(1971, 1981)])
T_col = daily[:, 0] / (RC * D); S_col = daily[:, 1] / (nat.RHO0 * D)     # column-mean temperature, salinity
classes = [(0, 51, "D = 50 m"), (51, 100, "50-100 m"), (100, 200, "100-200 m"), (200, 1000, "200-1000 m"), (1000, 1e5, "> 1000 m")]
for L in (1, 30):
    print(f"\n#### changes over {L} day(s)")
    for name, col, surf in (("SST ~ column-mean T", T_col, daily[:, 2]), ("SSS ~ column-mean S", S_col, daily[:, 3])):
        x = col[L:] - col[:-L]; y = surf[L:] - surf[:-L]
        xm, ym = x.mean(0), y.mean(0)
        cov = ((x - xm) * (y - ym)).mean(0); vx = ((x - xm) ** 2).mean(0); vy = ((y - ym) ** 2).mean(0)
        slope, r2 = cov / vx, cov ** 2 / (vx * vy)
        print(f"  {name}:")
        for lo, hi, lab in classes:
            sel = (D >= lo) & (D < hi)
            print(f"    {lab:11s} cells {sel.sum():6d}: slope median {np.median(slope[sel]):5.2f} (p25 {np.percentile(slope[sel], 25):5.2f}, p75 {np.percentile(slope[sel], 75):5.2f}); r2 median {np.median(r2[sel]):.2f}")
        sel = D <= 50
        for la, lab in ((lat > 66, "  D=50, Arctic"), ((lat > -30) & (lat < 30), "  D=50, tropics"), (lat < -60, "  D=50, Antarctic")):
            s2 = sel & la
            if s2.any():
                print(f"    {lab:15s} cells {s2.sum():5d}: slope median {np.median(slope[s2]):5.2f}; r2 median {np.median(r2[s2]):.2f}")
