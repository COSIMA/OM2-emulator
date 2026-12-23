"""v9 pool: for each epoch's weights, the pool run that blew up soonest after a saved state (1-2 days): emulator minus
ACCESS-OM2 on that state's last day, in the variable furthest beyond its ACCESS-OM2 1970-2003 range at a cell (in units of that range), the blow-up's cell circled"""
import os, sys, glob, numpy as np, torch, netCDF4, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = "/scratch/pawsey0364/txs156/OM2-emulator/"; sys.path.insert(0, R + "research/joint_v11f"); os.chdir(R + "research/joint_v11f"); os.environ["MODE"] = "eval"
import full; nat = full.nat
norm = nat.Normalisation(torch.load(nat.NATIVE_CACHE / "normalisation.pt", weights_only=False))
tm = np.flatnonzero(np.load("vbound/tmask.npy").ravel())
with netCDF4.Dataset(R + "rerun_step/output000/ocean/ocean_grid.nc") as g:
    lat, lon = (np.ma.filled(g[k][:], np.nan) for k in ("geolat_t", "geolon_t"))
H, W = lat.shape
names = ("column heat", "column salt", "SST", "SSS", "u", "v"); units = ("GJ/m²", "kg/m²", "°C", "psu", "m/s", "m/s"); scale = (1e-9, 1, 1, 1, 1, 1)
files = sorted(glob.glob(R + "native/v11f_epoch_maps/*.pt"), key=lambda f: int(os.path.basename(f).split("_")[2][1:]))[-8:]     # the last 8 epochs
span = torch.load(nat.NATIVE_CACHE / "ugrid" / "cell_range_v7.pt", weights_only=False)
lo, hi = span["lo"][:6].double(), span["hi"][:6].double(); width = (hi - lo).clamp(min=1.0)
fig, axes = plt.subplots(4, 2, figsize=(13, 15), constrained_layout=True); axes = axes.ravel()
for ax, f in zip(axes, files):
    b = os.path.basename(f)[:-3].split("_"); date, age, ep = int(b[0][1:]), int(b[1][1:]), int(b[2][1:])
    q = torch.load(f, map_location="cpu", weights_only=False)
    z = q["last2"][0, 6:12].float().flatten(1)[:, tm].double()               # (6, N) the last step's z
    out = torch.maximum(lo - z, z - hi) / width                          # how many of its own ACCESS-OM2 ranges a cell is beyond that range
    v, cell = divmod(int(out.nan_to_num(1e9).argmax()), out.shape[1]); beyond = float(out[v, cell])
    mean, std = norm.state(torch.tensor([date * nat.STEPS_PER_DAY - 1]))
    emu = (z * std[0] + mean[0])[v].numpy()
    y = int(str(np.datetime64("1970-01-01") + np.timedelta64(date - 1, "D"))[:4])
    k = date - 1 - nat.year_start_step(y) // nat.STEPS_PER_DAY
    acc = torch.load(nat.NATIVE_CACHE / "ugrid" / f"trainu_{y}.pt", weights_only=False, mmap=True)["daily"][k, v].double().numpy()
    d = np.full(H * W, np.nan); d[tm] = (emu - acc) * scale[v]; d = d.reshape(H, W)
    lim = np.nanpercentile(np.abs(d), 99.5)
    m = ax.pcolormesh(np.arange(W), np.arange(H), d, cmap="RdBu_r", vmin=-lim, vmax=lim, shading="auto")
    jj, ii = divmod(int(tm[cell]), W)
    ax.plot(ii, jj, "o", mfc="none", mec="k", ms=14, mew=1.5)
    when = str(np.datetime64("1970-01-01") + np.timedelta64(date - 1, "D"))
    ax.set_title(f"epoch {ep} weights: {names[v]}, day {age} of the run ({when})\nworst cell ({jj},{ii}) "
                 f"{lat[jj, ii]:.0f}°N {lon[jj, ii] % 360:.0f}°E ({beyond:.2g} ranges out), emulator {emu[cell] * scale[v]:.2g} vs ACCESS {acc[cell] * scale[v]:.2g} {units[v]}", fontsize=8)
    ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(m, ax=ax, shrink=0.8, label=f"emulator − ACCESS, {names[v]} ({units[v]}); ±99.5th pct")
    print(ep, names[v], when, (jj, ii), float(lat[jj, ii]), float(lon[jj, ii] % 360), emu[cell], acc[cell], lim, flush=True)
for ax in axes[len(files):]: ax.axis("off")
fig.suptitle("v11f pool free runs, last 8 epochs: emulator − ACCESS-OM2 on the last saved day before blow-up, per epoch's weights; the variable furthest beyond its ACCESS range\n"
             "emulator: last 1.5-h step of the day; ACCESS: that day's mean. Model grid (i, j), north at top", fontsize=10)
out = R + "research/joint/figs/pool_epoch_maps_v11f.png"; fig.savefig(out, dpi=110); print(out)
import shutil; shutil.copy(out, out.replace(".png", f"_to_e{ep}.png"))
