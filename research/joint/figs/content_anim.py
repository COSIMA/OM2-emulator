"""Animations of a joint test free run (full.py's RUN/free_test.pt), monthly means, one frame a month:
emulator | ACCESS-OM2 | emulator - ACCESS-OM2, for ocean heat content (OHC) and ocean salt content (OSC) per unit area.
Colour scales are fixed over the run. The blow-up month is dropped (the mean over it is non-finite).
usage: python content_anim.py RUN_DIR OUT_DIR ohc|osc [DIFF_LIMIT, to share a scale between runs]   -> OUT_DIR/<ohc|osc>/NNN.png"""
import sys, pathlib
import numpy as np, torch, netCDF4 as nc, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = "/scratch/pawsey0364/txs156/OM2-emulator"
run, out, which = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
f = torch.load(run / "free_test.pt", map_location="cpu", weights_only=False)
c, scale, name, unit = {"ohc": (0, 1e9, "Ocean heat content", "GJ m$^{-2}$"),
                        "osc": (1, 1e6, "Ocean salt content", "t m$^{-2}$")}[which]      # psu kg/m2 = g/m2 -> t/m2
keep = {m: x for m, x in f["monthly"] if torch.isfinite(x).all()}
months = list(keep)
emu = np.stack([x[c].numpy() for x in keep.values()]).astype(float) / scale
ref = np.stack([x[12 + c].numpy() for x in keep.values()]).astype(float) / scale
err = emu - ref
days = sum(np.isfinite(r["heat"]["global"]) for r in f["rows"])
cells = torch.load(f"{R}/ice/ice_year_1970.pt", weights_only=False, mmap=True)["cells"].numpy()
assert len(cells) == emu.shape[1]
with nc.Dataset(f"{R}/data/ryf9091_ocean/ocean_grid.nc") as d:
    glon, glat = np.asarray(d["geolon_t"][:], float), np.asarray(d["geolat_t"][:], float)
    area = np.asarray(d["area_t"][:], float).ravel()[cells]
assert np.isfinite(area).all() and area.max() < 1e12
mean = lambda x: (x * area).sum(-1) / area.sum()
ge, gr = mean(emu), mean(ref)
if which == "ohc":      # against the run's own daily global means, averaged over the first and last month
    for k in (0, -1):
        dd = [r for r in f["rows"] if str(np.datetime64("1970-01-01") + np.timedelta64(r["day"], "D"))[:7] == months[k]]
        print("check", months[k], len(dd), "days", ge[k], np.mean([r["heat"]["global"] for r in dd]), gr[k],
              np.mean([r["heat_access"]["global"] for r in dd]))
lon = np.where(glon < -280, glon + 360, glon)
def to2d(x):
    g = np.full(300 * 360, np.nan); g[cells] = x; return np.ma.masked_invalid(g.reshape(300, 360))
lo, hi = np.percentile(ref, [1, 99]); v = float(sys.argv[4]) if len(sys.argv) > 4 else np.percentile(np.abs(err), 99)
print(which, months[0], months[-1], len(months), "range", lo, hi, "diff", v, "max|diff|", np.abs(err).max(),
      "\nglobal diff", np.round((ge - gr)[[*range(0, len(months), 12), -1]], 5), "rms",
      np.round(np.sqrt(mean(err ** 2))[[*range(0, len(months), 12), -1]], 4))
plt.rcParams.update({"font.size": 10})
fig, axes = plt.subplots(1, 3, figsize=(18, 4.9), constrained_layout=True)
ims = []
for a, x, kw in zip(axes, (emu, ref, err), (dict(cmap="viridis", vmin=lo, vmax=hi),) * 2 + (dict(cmap="RdBu_r", vmin=-v, vmax=v),)):
    ims.append(a.pcolormesh(lon, glat, to2d(x[0]), shading="nearest", rasterized=True, **kw))
    a.set_facecolor("#bdbdbd"); a.set_xlim(-280, 80); a.set_ylim(-80, 90)
    a.set_xticks([-240, -180, -120, -60, 0, 60], ["120°E", "180°", "120°W", "60°W", "0°", "60°E"])
    a.set_yticks([-60, -30, 0, 30, 60], ["60°S", "30°S", "0°", "30°N", "60°N"])
fig.colorbar(ims[0], ax=axes[:2], shrink=0.85, extend="both", label=unit)
fig.colorbar(ims[2], ax=axes[2], shrink=0.85, extend="both", label=unit)
title = fig.suptitle("", fontsize=13)
fmt = "{:.2f}" if which == "ohc" else "{:.4f}"
sgn = "{:+.2f}" if which == "ohc" else "{:+.5f}"
(out / which).mkdir(parents=True, exist_ok=True)
for k, m in enumerate(months):
    for im, x in zip(ims, (emu, ref, err)):
        im.set_array(to2d(x[k]))
    axes[0].set_title(f"Emulator (free run)   global mean {fmt.format(ge[k])}")
    axes[1].set_title(f"ACCESS-OM2   global mean {fmt.format(gr[k])}")
    axes[2].set_title(f"Emulator − ACCESS-OM2   global mean {sgn.format(ge[k] - gr[k])}")
    title.set_text(f"{name} per unit area, {m} (month {k + 1} of {len(months)}; run {run.name}, non-finite on day {days + 1})")
    fig.savefig(out / which / f"{k:03d}.png", dpi=100)
    if k == 0: fig.set_layout_engine("none")
