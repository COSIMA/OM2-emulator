"""native/surface_depth.pt: per cell and calendar month, the depth h (m) over which a step's surface fluxes change SST
and SSS, from ACCESS-OM2's own steps 1970-1980 in open water (surface_stats.pt): the slope a of the step's SST change
on its heat flux, h = dt / (rho0 cp a). A cell-month's fit is used if it has >= MIN_STEPS steps, a positive slope
and r2 >= MIN_R2; otherwise the median of the cell's good months; otherwise (no good month, e.g. ice all year) the
median of the latitude band's good cells; then bounded to 5-500 m."""
import numpy as np, torch
DT, RHO0, CP0 = 5400.0, 1035.0, 3992.10322329649
MIN_STEPS, MIN_R2 = 100, 0.1
s = torch.load("/scratch/pawsey0364/txs156/OM2-emulator/research/ice_limit/surface_stats.pt", weights_only=False)
n, x, y, xx, xy, yy = (s[k][0] for k in ("n", "x", "y", "xx", "xy", "yy"))     # [0]: SST on heat flux; (12, N)
with np.errstate(all="ignore"):
    cov = xy / n - x * y / n ** 2; var = xx / n - (x / n) ** 2; vary = yy / n - (y / n) ** 2
    slope = cov / var; r2 = cov ** 2 / (var * vary)
    h = DT / (RHO0 * CP0 * slope)
good = (n >= MIN_STEPS) & (slope > 0) & (r2 >= MIN_R2) & np.isfinite(h)
print(f"good cell-months {good.mean():.1%}")
cell = np.where(good, h, np.nan)
cell_median = np.nanmedian(cell, 0)                                        # (N,)
import xarray as xr, sys
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat, native_pool as pool
grid = nat.Grid(pool.MONTHLY_PATH, pool.WEATHER_PATH, pool.RESTORE_TARGET_PATH)
with xr.open_dataset(pool.GRID_PATH) as g:
    lat = g["geolat_t"].values.ravel()[grid.ocean_cells]
band = np.floor(lat / 5).astype(int)
fallback = cell_median.copy()
for b in np.unique(band):
    sel = band == b
    v = np.nanmedian(cell_median[sel]) if np.isfinite(cell_median[sel]).any() else np.nanmedian(cell_median)
    fallback[sel & ~np.isfinite(cell_median)] = v
out = np.where(good, h, fallback[None, :])
out = np.clip(out, 5.0, 500.0)
print(f"cells with no good month: {(~np.isfinite(cell_median)).mean():.1%}")
print("h (m) quantiles: " + " ".join(f"p{q} {np.percentile(out, q):.0f}" for q in (5, 25, 50, 75, 95)))
for name, la in (("tropics 10S-10N", (-10, 10)), ("subtropics 20-40", (20, 40)), ("N 50-65N", (50, 65)), ("Southern 50-65S", (-65, -50)), ("Arctic >70N", (70, 90))):
    sel = (np.abs(lat) >= min(abs(la[0]), abs(la[1]))) & (np.abs(lat) <= max(abs(la[0]), abs(la[1]))) if la[0] >= 0 and la[1] > 0 and name.startswith("subtrop") else (lat >= la[0]) & (lat <= la[1])
    print(f"  {name:18s} median h by month: " + " ".join(f"{np.median(out[m, sel]):.0f}" for m in range(12)))
torch.save({"h": torch.from_numpy(out).float(), "min_steps": MIN_STEPS, "min_r2": MIN_R2, "years": s["years"]},
           "/scratch/pawsey0364/txs156/OM2-emulator/native/surface_depth.pt")
c = int(np.argmin((lat - 4.5) ** 2 + 1e9 * (grid.ocean_cells < 0)))
