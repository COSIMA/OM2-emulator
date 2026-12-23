import sys, numpy as np, xarray as xr
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
from Experiment import native_pool as pool
grid = nat.Grid(pool.MONTHLY_PATH, pool.WEATHER_PATH, pool.RESTORE_TARGET_PATH)
H, W = grid.mask.shape; cells = np.asarray(grid.ocean_cells)
with xr.open_dataset(pool.GRID_PATH) as g:
    glat = g["geolat_t"].values.ravel()[cells]; glon = (g["geolon_t"].values.ravel()[cells] + 180) % 360 - 180
nlat = np.repeat(grid.latitude, W)[cells]; nlon = (np.tile(grid.longitude, H)[cells] + 180) % 360 - 180
for la, lo in [(84, -74), (86, -74), (87, -74), (87, -142), (89, -76), (90, -76), (90, -124), (88, -76), (25, -78)]:
    i = np.argmin((nlat - la) ** 2 + ((nlon - lo + 180) % 360 - 180) ** 2)
    print(f"nominal {la},{lo} -> geographic {glat[i]:.1f},{glon[i]:.1f}")
