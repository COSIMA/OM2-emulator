"""Is the grid file's ht the depth of the columns' water? Column-mean S = salt content / (rho0 ht) should be ~30-36
psu nearly everywhere. Try ht as given and shifted by one cell, and the effective depth from the content itself."""
import sys
import numpy as np
import torch
import xarray as xr
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
from Experiment import native_pool as pool
grid = nat.Grid(pool.MONTHLY_PATH, pool.WEATHER_PATH, pool.RESTORE_TARGET_PATH)
norm = nat.Normalisation(torch.load(nat.NATIVE_CACHE / "normalisation.pt", weights_only=False))
data = pool.TrainData([1981], grid, norm, "cpu")
day = nat.year_start_step(1981) // nat.STEPS_PER_DAY + 180
z = data.day_z(torch.tensor([day]))[0].double()
mean, std = norm.state(torch.tensor([day * nat.STEPS_PER_DAY + 8]))
x = (z[None] * std + mean)[0].numpy()
salt, heat = x[1], x[0]
with xr.open_dataset(pool.GRID_PATH) as g:
    ht = g["ht"].values; kmt = g["kmt"].values
    print("grid shapes", ht.shape, grid.mask.shape)
ok = lambda S: np.mean((S > 28) & (S < 37))
for dy in (-1, 0, 1):
    for dx in (-1, 0, 1):
        h = np.roll(np.roll(ht, dy, 0), dx, 1).ravel()[grid.ocean_cells]
        S = salt / (nat.RHO0 * h)
        print(f"shift dy {dy:+d} dx {dx:+d}: fraction with column-mean S in 28-37: {ok(S):.3f}; median {np.nanmedian(S):.2f}")
h = ht.ravel()[grid.ocean_cells]
S = salt / (nat.RHO0 * h)
for lo, hi in ((0, 60), (60, 200), (200, 1000), (1000, 7000)):
    sel = (h >= lo) & (h < hi)
    print(f"ht {lo}-{hi} m: {sel.sum()} cells, column-mean S median {np.nanmedian(S[sel]):.2f}, p5 {np.nanpercentile(S[sel], 5):.2f}, p95 {np.nanpercentile(S[sel], 95):.2f}")
D_eff = salt / (nat.RHO0 * 34.7)
print("effective depth (salt / rho0 / 34.7) vs ht: median ratio", np.nanmedian(D_eff / h), "p5", np.nanpercentile(D_eff / h, 5), "p95", np.nanpercentile(D_eff / h, 95))
print("shelf ht<=60: D_eff percentiles", np.nanpercentile(D_eff[h <= 60], [5, 25, 50, 75, 95]))
