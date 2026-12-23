"""Column heat content: ACCESS-OM2, emulator, difference (last 12 months of the free run), and the global-mean series."""
import numpy as np, torch, netCDF4, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
R = "/scratch/pawsey0364/txs156/OM2-emulator/"
RUNS = [("v4, epoch 16", "joint_v4_free_epoch_016"), ("aug1 reference", "joint_aug1_abl2_ref")]
fv = torch.load(R + f"native/{RUNS[0][1]}/free_test.pt", weights_only=False, mmap=True)
MONTH = sorted(dict(fv["monthly"]))[-1]; NDAYS = len(fv["rows"])
tm = np.load(R + "research/joint/vbound/tmask.npy").astype(bool); cells = np.flatnonzero(tm.ravel())
with netCDF4.Dataset(R + "rerun_step/output000/ocean/ocean_grid.nc") as g:
    lon, lat = (np.ma.filled(g[k][:], np.nan).astype(float) for k in ("geolon_t", "geolat_t"))
grid2 = lambda v: (lambda a: (a.__setitem__(cells, v), np.ma.masked_invalid(a.reshape(tm.shape)))[1])(np.full(tm.size, np.nan))
area = torch.load(R + "research/joint/vbound/cice_areas.pt", weights_only=False)["tarea"].double().flatten()
area = area if len(area) == len(cells) else area[torch.from_numpy(cells)]
area = area.numpy()
seq = LinearSegmentedColormap.from_list("s", ["#eef4fb", "#9cc3ea", "#3f86cf", "#174a86", "#08244a"])
div = LinearSegmentedColormap.from_list("d", ["#0b3c7a", "#4c8fd0", "#b5d0ea", "#eeeeec", "#f2c0a8", "#d9694a", "#8c1c13"])
try:
    import cartopy.crs as ccrs; proj = ccrs.Robinson(central_longitude=200); pc = ccrs.PlateCarree(); kw = {"projection": proj}
except ImportError:
    pc = None; kw = {}
print("cartopy", pc is not None)
fig = plt.figure(figsize=(15, 11.5), facecolor="white")
gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, .75], hspace=.34, wspace=.06)
def panel(pos, v, cmap, lo, hi, title):
    ax = fig.add_subplot(pos, **kw)
    if pc: 
        im = ax.scatter(lon.ravel()[cells], lat.ravel()[cells], c=v, s=1.3, marker="s", lw=0, cmap=cmap, vmin=lo, vmax=hi, transform=pc, rasterized=True); ax.set_global()
    else:
        x = (lon.ravel()[cells] - 20) % 360 + 20
        im = ax.scatter(x, lat.ravel()[cells], c=v, s=1.6, marker="s", lw=0, cmap=cmap, vmin=lo, vmax=hi, rasterized=True)
        ax.set(xlim=(20, 380), ylim=(-80, 90)); ax.set_xticks([60, 120, 180, 240, 300, 360]); ax.set_xticklabels(["60E", "120E", "180", "120W", "60W", "0"], fontsize=8); ax.set_yticks([-60, -30, 0, 30, 60]); ax.tick_params(labelsize=8, color="#999")
        if pos.colspan.start: ax.set_yticklabels([])
    ax.set_facecolor("#d9d9d6"); ax.set_title(title, fontsize=11, loc="left", color="#222"); return ax, im
series = {}; DL = (10, 10)
for r, (name, d) in enumerate(RUNS):
    f = torch.load(R + f"native/{d}/free_test.pt", weights_only=False, mmap=True)
    mo = f["monthly"]; last = dict(mo); keys = [MONTH]; print(name, keys[0], keys[-1], "days", len(f["rows"]))
    x = torch.stack([last[k].double() for k in keys]).mean(0)
    e, a = x[0].numpy() / 1e9, x[12].numpy() / 1e9; df = e - a
    w = lambda v: float((v * area).sum() / area.sum())
    print(f"  means GJ/m2: ACCESS {w(a):.2f} emulator {w(e):.2f} diff {w(df):.2f} rms {w(df**2)**.5:.2f}; pct diff 1/5/50/95/99", np.percentile(df, [1, 5, 50, 95, 99]).round(1), "range ACCESS", np.percentile(a, [0, 1, 99, 100]).round(1))
    a1, i1 = panel(gs[r, 0], a, seq, -20, 110, f"ACCESS-OM2 (mean {w(a):.1f})")
    a2, i1 = panel(gs[r, 1], e, seq, -20, 110, f"Emulator, {name} (mean {w(e):.1f})")
    a3, i2 = panel(gs[r, 2], df, div, -DL[r], DL[r], f"Emulator − ACCESS-OM2 ({w(df):+.1f}, rms {w(df**2)**.5:.1f})")
    c1 = fig.colorbar(i1, ax=[a1, a2], orientation="horizontal", fraction=.05, pad=.11, aspect=50, extend="both"); c2 = fig.colorbar(i2, ax=a3, orientation="horizontal", fraction=.05, pad=.11, aspect=25, extend="both")
    c1.set_label("GJ/m²", fontsize=9); c2.set_label("GJ/m²", fontsize=9)
    for c in (c1, c2): c.ax.tick_params(labelsize=8); c.outline.set_visible(False)
    rows = f["rows"][:NDAYS]; t = 2005 + 31 / 365 + np.arange(len(rows)) / 365.25
    series[name] = (t, np.array([q["heat"]["global"] for q in rows]), np.array([q["heat_access"]["global"] for q in rows]))
ax = fig.add_subplot(gs[2, :])
t, _, acc = series["v4, epoch 16"]; ax.plot(t, acc, color="#333", lw=2, label="ACCESS-OM2")
for (n, _), col in zip(RUNS, ("#2a78d6", "#d9694a")): ax.plot(series[n][0], series[n][1], color=col, lw=2, label=n)
ax.set_title("Global-mean column heat content (GJ/m²)", fontsize=11, loc="left", color="#222"); ax.grid(axis="y", color="#e6e6e3", lw=.8); ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, fontsize=10, loc="upper center", ncols=3); ax.set_xlim(2005.05, t[-1] + .03); ax.xaxis.set_major_formatter(lambda v, _: f"{v:.1f}")
fig.suptitle(f"Ocean column heat content, free run from 1 Feb 2005: mean of {MONTH} (after {NDAYS} days)", x=.125, y=.94, ha="left", fontsize=13)
fig.savefig(R + "research/joint/figs/ohc_maps_v4.png", dpi=130, bbox_inches="tight")
