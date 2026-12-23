import sys, torch, numpy as np
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
from Experiment import native_pool as pool
grid = nat.Grid(pool.MONTHLY_PATH, pool.WEATHER_PATH, pool.RESTORE_TARGET_PATH)
m = torch.load(sys.argv[1], weights_only=False)
x = m["monthly"].numpy()        # (months, 8, N)
names = m["globals"]
H, W = len(grid.latitude), len(grid.longitude)
cells = np.asarray(grid.ocean_cells)
lat = np.repeat(grid.latitude, W)[cells]; lon = np.tile(grid.longitude, H)[cells]
print("months", m["months"])
base = x[0]
for v in range(8):
    for mo in (4, 5, 6):
        d = np.abs(x[mo, v] - base[v]); s = np.nanstd(base[v])
        bad = np.where(~np.isfinite(x[mo, v]))[0]
        i = int(np.nanargmax(d))
        print(f"{names[v][:14]:14s} month {mo+1}: nan cells {len(bad):5d}; max |change| {d[i]:.3g} (std {s:.3g}) at lat {lat[i]:.1f} lon {lon[i]:.1f}, value {x[mo, v, i]:.4g} (Jan {base[v, i]:.4g})")
