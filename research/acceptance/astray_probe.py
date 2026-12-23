import glob, torch, numpy as np, xarray as xr
D = "/scratch/pawsey0364/txs156/OM2-emulator/native/freerun/driftpilot_1981_1983"
VARS = ["heat", "salt", "SST", "SSS", "u", "v"]
fs = sorted(glob.glob(D + "/astray_member_*.pt"))
a = torch.load(fs[0], weights_only=False)
print({k: (tuple(v.shape) if hasattr(v, "shape") else type(v).__name__ if not isinstance(v, (int, float, str)) else v) for k, v in a.items()})
g = xr.open_dataset("/software/projects/pawsey0364/txs156/OM2-emulator-data/data/ocean_grid_10.nc")
import sys; sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat, native_pool as pool
grid = nat.Grid(pool.MONTHLY_PATH, pool.WEATHER_PATH, pool.RESTORE_TARGET_PATH)
lat = g["geolat_t"].values.ravel()[grid.ocean_cells]; lon = g["geolon_t"].values.ravel()[grid.ocean_cells]
days = []
for f in fs:
    a = torch.load(f, weights_only=False)
    ring = a["ring"].float()                         # (60, 6, N) z
    last = ring[-1].abs()
    v, c = divmod(int(last.argmax()), last.shape[-1])
    # first day in the ring any |z| > 10, and where
    big = (ring.abs() > 10).any(-1).any(-1)
    first = int(big.float().argmax()) if big.any() else -1
    d = a.get("astray_day", a.get("day", -1))
    days.append(d)
    print(f"{f[-7:-3]}: astray_day {d}  worst at end {VARS[v]} z={float(last.max()):.0f} at {lat[c]:.1f},{lon[c]:.1f}; ring day first |z|>10: {first}")
