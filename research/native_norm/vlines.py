import sys, numpy as np, torch, xarray as xr, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
norm = nat.Normalisation(torch.load(nat.NATIVE_CACHE / "normalisation.pt", weights_only=False))
monthly = xr.open_dataset("/software/projects/pawsey0364/txs156/OM2-emulator-data/data/1deg_ocean_heat_emulator_data_v5.nc")
mask = np.isfinite(monthly["total_surface_heat_flx"].isel(time=0).values); cells = np.flatnonzero(mask.ravel())
lat = monthly["yt_ocean"].values; lon = monthly["xt_ocean"].values; H, W = mask.shape
grid = xr.open_dataset("/software/projects/pawsey0364/txs156/OM2-emulator-data/data/ocean_grid_10.nc")
print(list(grid.data_vars)[:20])
def g(x):
    out = np.full(H * W, np.nan); out[cells] = x; return out.reshape(H, W)
step = nat.year_start_step(1975) + 14 * 16 + 8
mean, std = norm.state(torch.tensor([step])); mean, std = mean[0].numpy(), std[0].numpy()
vm, vs, us = g(mean[5]), g(std[5]), g(std[4])
dlat = np.gradient(lat)
fig, axes = plt.subplots(1, 4, figsize=(16, 6), sharey=True, constrained_layout=True)
axes[0].plot(np.nanmean(vm, 1), lat); axes[0].set_title("v mean, zonal average (m/s)")
axes[1].plot(np.nanmean(vs, 1), lat, label="v"); axes[1].plot(np.nanmean(us, 1), lat, label="u"); axes[1].legend(); axes[1].set_title("spread, zonal average (m/s)")
axes[2].plot(dlat, lat); axes[2].set_title("grid row spacing (deg latitude)")
im = axes[3].pcolormesh(lon[150:260] if False else lon, lat, vs, vmin=0, vmax=0.15, shading="auto"); axes[3].set_ylim(-30, 30); axes[3].set_title("v spread, 30S-30N")
for ax in axes: ax.grid(alpha=.3)
for ax in axes[:3]: ax.set_ylim(-80, 90)
fig.savefig("v_lines.png", dpi=100)
rows = np.argsort(-np.nan_to_num(np.nanmean(vs, 1)))[:8]
print("rows with the largest zonal-mean v spread (lat, spread, dlat):", [(round(float(lat[r]), 2), round(float(np.nanmean(vs[r])), 3), round(float(dlat[r]), 3)) for r in sorted(rows)])
