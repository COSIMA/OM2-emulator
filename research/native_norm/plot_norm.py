"""Maps of the native normalisation (mean and spread) and the normalisation check (ACCESS-OM2's own z-scores)."""
import sys
import numpy as np, torch, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
import xarray as xr

OUT = "/scratch/pawsey0364/txs156/OM2-emulator/research/native_norm/"
C = nat.NATIVE_CACHE
new = torch.load(C / "normalisation.pt", weights_only=False)
old = torch.load(C / "normalisation_1970_1974.pt", weights_only=False)
monthly = xr.open_dataset("/software/projects/pawsey0364/txs156/OM2-emulator-data/data/1deg_ocean_heat_emulator_data_v5.nc")
mask = np.isfinite(monthly["total_surface_heat_flx"].isel(time=0).values)
cells = np.flatnonzero(mask.ravel())
lat, lon = monthly["yt_ocean"].values, monthly["xt_ocean"].values
H, W = mask.shape
names = ["Heat content", "Salt content", "SST", "SSS", "Surface u", "Surface v"]
units = ["J/m²", "psu kg/m²", "°C", "psu", "m/s", "m/s"]

def grid(x):
    g = np.full(H * W, np.nan); g[cells] = x; return g.reshape(H, W)

def at(norm, step):
    n = nat.Normalisation(norm)
    mean, std = n.state(torch.tensor([step]))
    return mean[0].numpy(), std[0].numpy()

# mid-January and mid-July 1975, midday UTC
steps = {"15 Jan": nat.year_start_step(1975) + 14 * 16 + 8, "15 Jul": nat.year_start_step(1975) + 195 * 16 + 8}
for what, idx in (("mean", 0), ("std", 1)):
    fig, axes = plt.subplots(6, 2, figsize=(12, 19), constrained_layout=True)
    for col, (label, step) in enumerate(steps.items()):
        field = at(new, step)[idx]
        for v in range(6):
            ax = axes[v, col]
            x = grid(field[v])
            if what == "mean" and v in (4, 5):
                lim = np.nanpercentile(np.abs(x), 99); cmap, vmin, vmax = "RdBu_r", -lim, lim
            else:
                vmin, vmax = np.nanpercentile(x, [1, 99]); cmap = "viridis"
            im = ax.pcolormesh(lon, lat, x, cmap=cmap, vmin=vmin, vmax=vmax, shading="auto")
            ax.set_title(f"{names[v]}: {what}, {label} ({units[v]})", fontsize=10)
            ax.set_xticks([]); ax.set_yticks([])
            fig.colorbar(im, ax=ax, shrink=0.8)
    fig.suptitle(f"Native normalisation fitted on 1970–1980: {'normal value (mean)' if what == 'mean' else 'spread (std)'}", fontsize=13)
    fig.savefig(OUT + f"normalisation_{what}.png", dpi=110)
    plt.close(fig)

# Normalisation check: ACCESS-OM2's own daily states, every 10th day, as z-scores under each normalisation
years = list(range(1970, 1986))
stats = {k: {"rms": [], "max": []} for k in ("old", "new")}
for y in years:
    d = torch.load(C / f"train_{y}.pt", weights_only=False, mmap=True)
    days = torch.arange(0, d["daily"].shape[0], 10)
    st = (days + nat.year_start_step(y) // nat.STEPS_PER_DAY) * nat.STEPS_PER_DAY + 7
    x = d["daily"][days].double()
    for key, norm in (("old", old), ("new", new)):
        mean, std = nat.Normalisation(norm).state(st)
        z = (x - mean) / std
        stats[key]["rms"].append(z.pow(2).mean(dim=(0, 2)).sqrt().numpy())
        stats[key]["max"].append(z.abs().amax(dim=(0, 2)).numpy())
    print(y, "new rms", np.round(stats["new"]["rms"][-1], 2), "max", np.round(stats["new"]["max"][-1], 1), flush=True)
fig, axes = plt.subplots(2, 6, figsize=(20, 6.5), constrained_layout=True, sharex=True)
for v in range(6):
    for row, kind in enumerate(("rms", "max")):
        ax = axes[row, v]
        for key, colour, label in (("old", "#b0b0b0", "fitted 1970–74 (old)"), ("new", "#1f6fb4", "fitted 1970–80 (new)")):
            ax.plot(years, [s[v] for s in stats[key][kind]], color=colour, lw=2, marker="o", ms=3, label=label)
        ax.axvspan(1970, 1980, color="#1f6fb4", alpha=0.06)
        if kind == "max":
            ax.axhline(nat.STATE_LIMIT, color="#c0392b", lw=1, ls="--")
            ax.axhline(50, color="#c0392b", lw=1, ls=":")
            ax.set_yscale("log")
        ax.set_title(f"{names[v]}: {'typical size (rms z)' if kind == 'rms' else 'largest |z|'}", fontsize=10)
        ax.grid(alpha=0.3)
axes[0, 0].legend(frameon=False, fontsize=8)
axes[1, 0].text(1970.3, 520, "blow-up limit now (500)", color="#c0392b", fontsize=7)
axes[1, 0].text(1970.3, 54, "old limit (50)", color="#c0392b", fontsize=7)
fig.suptitle("Normalisation check: ACCESS-OM2's own daily states as z-scores (shaded: the years the new one is fitted on)", fontsize=12)
fig.savefig(OUT + "normalisation_check.png", dpi=110)
print("done", flush=True)
