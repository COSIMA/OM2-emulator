"""NativeDissipation on the real grid: the tripole fold pairing (geolat/geolon of i and W-1-i on the top row), the
channel cells (where), conservation of a scalar's sum, and the damping of a checkerboard."""
import sys, torch, numpy as np, xarray as xr
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
from Experiment import native_pool as pool
grid = nat.Grid(pool.MONTHLY_PATH, pool.WEATHER_PATH, pool.RESTORE_TARGET_PATH)
mask = torch.from_numpy(grid.mask.astype("float32")); H, W = mask.shape
with xr.open_dataset(pool.GRID_PATH) as g:
    lat, lon = g["geolat_t"].values, g["geolon_t"].values
i = np.arange(W); j = W - 1 - i
def dist(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = map(np.deg2rad, (la1, lo1, la2, lo2))
    return 6371 * 2 * np.arcsin(np.sqrt(np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2))
print("fold pair distance (km): max %.0f; top-row east-neighbour distance: median %.0f, max %.0f" % (
    dist(lat[-1, i], lon[-1, i], lat[-1, j], lon[-1, j]).max(), np.median(dist(lat[-1, i], lon[-1, i], lat[-1, (i + 1) % W], lon[-1, (i + 1) % W])),
    dist(lat[-1, i], lon[-1, i], lat[-1, (i + 1) % W], lon[-1, (i + 1) % W]).max()))
print("fold pairing: max |dlat| %.4f deg, max |dlon| %.4f deg (top row lat %.2f-%.2f)" % (
    np.abs(lat[-1, i] - lat[-1, j]).max(), np.abs((lon[-1, i] - lon[-1, j] + 180) % 360 - 180).max(), lat[-1].min(), lat[-1].max()))
d = nat.NativeDissipation(mask, nat.DISSIPATION)
z = torch.randn(1, 6, H, W) * mask
out = d(z)
print("sum change of SST z (scalar, should be ~0):", float((out - z)[0, 2].sum()), " columns unchanged:", bool((out[:, :2] == z[:, :2]).all()))
cb = ((torch.arange(H)[:, None] + torch.arange(W)[None]) % 2 * 2 - 1).float()[None, None].repeat(1, 6, 1, 1) * mask
y = cb.clone()
for _ in range(16):
    y = d(y)
print("checkerboard SST amplitude after a day (rms ratio):", float(y[0, 2].pow(2).sum().sqrt() / cb[0, 2].pow(2).sum().sqrt()))
