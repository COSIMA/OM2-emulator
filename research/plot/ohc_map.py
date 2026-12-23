"""Mean ocean heat content per area (GJ/m2), over months [M0, M1) of a free run: ACCESS-OM2, the emulator's ensemble
mean (physical: mean and std added back), and their difference."""
import sys
from pathlib import Path
import numpy as np
import torch
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
from Experiment import native_pool as pool

RUN, OUT, M0, M1 = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
OM2 = Path("/scratch/pawsey0364/txs156/OM2-emulator/native/freerun/accessom2_1981_2005/accessom2.pt")
grid = nat.Grid(pool.MONTHLY_PATH, pool.WEATHER_PATH, pool.RESTORE_TARGET_PATH)
om2 = torch.load(OM2, weights_only=False)["monthly"].numpy().reshape(-1, 8, len(grid.ocean_cells))
truth = om2[M0:M1, 0].astype(np.float64).mean(0)
ens = np.zeros_like(truth); n = 0
for f in sorted(RUN.glob("member_*.pt")):
    ens += torch.load(f, weights_only=False)["monthly"][M0:M1, 0].double().numpy().mean(0); n += 1
ens /= n
ny, nx = grid.mask.shape
def to_map(v):
    m = np.full(ny * nx, np.nan); m[grid.ocean_cells] = v / 1e9      # monthly heat is J/m2 (daily totals: x * cell_area)
    return m.reshape(ny, nx); return m.reshape(ny, nx)
T, E = to_map(truth), to_map(ens)
D = E - T
with xr.open_dataset(pool.GRID_PATH) as g:
    names = list(g.variables)
    x = g["xt_ocean"].values if "xt_ocean" in names else np.arange(nx)
    y = g["yt_ocean"].values if "yt_ocean" in names else np.arange(ny)
fig, axes = plt.subplots(3, 1, figsize=(9, 11.5), constrained_layout=True)
lim = np.nanpercentile(np.abs(T), 99)
for ax, field, title in [(axes[0], T, "ACCESS-OM2"), (axes[1], E, f"Emulator, {n}-member ensemble mean")]:
    im = ax.pcolormesh(x, y, field, cmap="viridis", vmin=np.nanpercentile(T, 1), vmax=np.nanpercentile(T, 99), shading="auto")
    ax.set_title(title, loc="left", fontsize=11)
    fig.colorbar(im, ax=ax, label="Heat content (GJ/m²)", shrink=0.85)
dl = np.nanpercentile(np.abs(D), 99)
im = axes[2].pcolormesh(x, y, D, cmap="RdBu_r", vmin=-dl, vmax=dl, shading="auto")
axes[2].set_title("Emulator − ACCESS-OM2", loc="left", fontsize=11)
fig.colorbar(im, ax=axes[2], label="GJ/m²", shrink=0.85)
for ax in axes:
    ax.set_facecolor("#e6e6e6"); ax.set_ylabel("Latitude (°)")
axes[2].set_xlabel("Longitude (°)")
months = np.datetime64("1981-01") + np.arange(M0, M1)
fig.suptitle(f"Mean ocean heat content, {months[0]} to {months[-1]} (growth pilot free run)", x=0.02, ha="left", fontsize=12)
fig.savefig(OUT, dpi=140)
w = grid.area / grid.area.sum()
d = (ens - truth) / 1e9
tt = truth / 1e9
print(f"area-mean OHC ACCESS-OM2 {np.sum(w * tt):.3f} GJ/m2; emulator {np.sum(w * ens) / 1e9:.3f}")
print(f"difference: area-mean {np.sum(w * d):+.4f}, area-rms {np.sqrt(np.sum(w * d**2)):.4f}, 99th pct |d| {dl:.3f} GJ/m2; "
      f"rms / spatial std {np.sqrt(np.sum(w * d**2)) / np.sqrt(np.sum(w * (tt - np.sum(w * tt))**2)):.4f}")
