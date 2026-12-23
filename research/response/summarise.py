"""Combine response.py's GPUs: per cell lambda (per day) for heat and salt, raw and limited; the fraction of cells
amplifying; values at the free runs' failure sites; a map."""
import sys, glob
import numpy as np
import torch
import xarray as xr
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
from Experiment import native_pool as pool
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

OUT = sys.argv[1]
parts = [torch.load(f) for f in sorted(glob.glob(f"{OUT}/gpu*.pt"))]
a2 = sum(p["a2"] for p in parts)
grid = nat.Grid(pool.MONTHLY_PATH, pool.WEATHER_PATH, pool.RESTORE_TARGET_PATH)
with xr.open_dataset(pool.GRID_PATH) as g:
    lat = g["geolat_t"].values.ravel()[grid.ocean_cells]; lon = g["geolon_t"].values.ravel()[grid.ocean_cells]
    H, W = g["geolat_t"].shape
sites = {"Ross shelf": (-77.1, -195.5), "Kara Sea": (71.8, 73.4), "Barrow Strait": (74.8, -87.0), "Weddell shelf": (-74.4, -24.5),
         "Gulf of Papua": (-5.5, -213.5), "Persian Gulf": (24.6, 55.5), "Amazon mouth": (0.2, -50.5), "Gulf of Bothnia": (60.0, 23.5)}
print(f"{len(parts)} dates x {16} anomalies; lambda per day (<0 restores, >0 amplifies)")
lam = {}
for key in ("raw", "lim"):
    lam[key] = (sum(p[f"dTa_{key}"] for p in parts) / a2.clamp(min=1e-30)).numpy()
    for v, name in enumerate(("heat", "salt")):
        L = lam[key][v]
        print(f"  {key:3s} {name}: amplifying cells {np.mean(L > 0):.1%}; median {np.median(L):+.3f}/day; "
              f"> +0.05/day: {np.mean(L > 0.05):.2%}; < -0.05/day: {np.mean(L < -0.05):.1%}")
for name, (la, lo) in sites.items():
    i = int(np.argmin(np.abs(lat - la) + np.abs(lon - lo)))
    print(f"  {name:15s}: heat {lam['raw'][0, i]:+.3f} raw, {lam['lim'][0, i]:+.3f} limited;  salt {lam['raw'][1, i]:+.3f} raw, {lam['lim'][1, i]:+.3f} limited")
fig, axes = plt.subplots(2, 1, figsize=(12, 9))
for v, (ax, name) in enumerate(zip(axes, ("heat", "salt"))):
    m = np.full(H * W, np.nan); m[grid.ocean_cells] = lam["raw"][v]
    im = ax.pcolormesh(m.reshape(H, W), cmap="RdBu_r", vmin=-0.3, vmax=0.3)
    ax.set_title(f"{name}: the network's transport response to a column anomaly (per day; red amplifies, blue restores)", loc="left", fontsize=10)
    ax.set_xticks([]); ax.set_yticks([]); fig.colorbar(im, ax=ax, shrink=0.8)
fig.tight_layout(); fig.savefig(f"{OUT}/response_map.png", dpi=110)
print("map saved")
