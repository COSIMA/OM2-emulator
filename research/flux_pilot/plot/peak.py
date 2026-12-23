import glob, sys
import numpy as np, torch, xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat, native_pool as pool
D = "/scratch/pawsey0364/txs156/OM2-emulator/native/freerun/fluxpilot_1981_1983"
files = sorted(glob.glob(D + "/member_*.pt"))
ms = [torch.load(f, weights_only=False) for f in files]
peak = np.stack([m["peak"].numpy() for m in ms])            # (M, days, 6)
peak = np.where(np.isfinite(peak), peak, np.nan)
cell = np.stack([m["peak_cell"].numpy() for m in ms])
astray = [m["astray_day"] for m in ms]
first = ms[0]["first_day"]
dates = np.datetime64("1970-01-01") + first + np.arange(peak.shape[1])
grid = nat.Grid(pool.MONTHLY_PATH, pool.WEATHER_PATH, pool.RESTORE_TARGET_PATH)
with xr.open_dataset(pool.GRID_PATH) as g:
    lat = g["geolat_t"].values.ravel()[grid.ocean_cells]; lon = g["geolon_t"].values.ravel()[grid.ocean_cells]
names = ["Heat column", "Salt column", "SST", "SSS", "u", "v"]
fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True, sharey=True)
for v, ax in enumerate(axes.ravel()):
    ax.fill_between(dates, peak[:, :, v].min(0), peak[:, :, v].max(0), color="#2a6fdb", alpha=0.18, lw=0, label="member range")
    ax.plot(dates, np.median(peak[:, :, v], 0), color="#2a6fdb", lw=1.6, label="median of members")
    ax.axhline(500, color="#b00020", lw=1, ls="--"); ax.axhspan(50, 80, color="#888", alpha=0.15, lw=0)
    for d, lab in (("1982-07-13", "Barrow Strait\nblew up"), ("1982-09-27", "Niger\nblew up")):
        ax.axvline(np.datetime64(d), color="#555", lw=0.8, ls=":")
    ax.set_yscale("log"); ax.set_ylim(3, 800)
    import matplotlib.dates as mdates
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7))); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.tick_params(axis="x", labelsize=8, rotation=0); ax.set_title(names[v], fontsize=10); ax.grid(alpha=0.25, lw=0.5)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    # where the peak sits when it first passes 100 (member 0)
    k = np.argmax(peak[0, :, v] > 100) if (peak[0, :, v] > 100).any() else None
    if k is not None:
        c = cell[0, k, v]; ax.text(0.02, 0.97, f"passes 100 on {str(dates[k])[:10]}\nat {lat[c]:.0f}N {lon[c]:.0f}E", transform=ax.transAxes, fontsize=8, va="top", color="#333")
    else:
        ax.text(0.02, 0.97, "stays below 100", transform=ax.transAxes, fontsize=8, va="top", color="#333")
axes[0, 0].text(np.datetime64("1982-01-10"), 560, "astray limit 500", fontsize=7, color="#b00020")
axes[0, 0].text(np.datetime64("1981-01-10"), 55, "ACCESS-OM2's own extremes", fontsize=7, color="#555")
axes[0, 0].legend(frameon=False, fontsize=8, loc="lower right")
fig.suptitle(f"Flux pilot free run 1981-1983, {len(ms)} members: largest |z| in the ocean each day (astray: {sum(a >= 0 for a in astray)})", fontsize=11)
fig.text(0.5, 0.005, "Dotted: the days the earlier runs (no flux term) went astray. Log scale.", ha="center", fontsize=8, color="#555")
fig.tight_layout(rect=(0, 0.02, 1, 0.97))
fig.savefig("/scratch/pawsey0364/txs156/OM2-emulator/research/flux_pilot/plot/peak_z.png", dpi=140)
for v in range(6):
    print(f"{names[v]:12s} max over run {np.nanmax(peak[:, :, v]):6.1f}  first day median > 100: {str(dates[np.argmax(np.nanmedian(peak[:, :, v], 0) > 100)])[:10] if (np.nanmedian(peak[:, :, v], 0) > 100).any() else 'never'}")
print("astray", astray)
