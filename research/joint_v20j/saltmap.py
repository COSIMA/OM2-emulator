"""the alarm-off run: are the too-salty surface cells single or regions? patches (4 neighbours, periodic) of cells > 3 psu over normal, and of cells at the limit"""
import re, os, numpy as np, torch, fast, full, netCDF4
from pathlib import Path; from scipy import ndimage
full.npl.WEATHER_PATH = Path("/scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt"); torch.Tensor.pin_memory = lambda self, *a, **k: self
nat = full.nat; P = "/scratch/pawsey0364/txs156/OM2-emulator/native/joint_v15f_long/pool/"; grid, norm, step, ice, joint, *_ = full.build(torch.device("cpu")); c = step.coupler
cells = np.asarray(grid.ocean_cells); A = c.cell_area.double().numpy(); g = netCDF4.Dataset(fast.baro.GRID); lat, lon = (np.ma.filled(g[k][:], 0).squeeze() for k in ("geolat_t", "geolon_t")); ht = joint.ht.numpy()
def G(x, f=0.0): o = np.full(300 * 360, f); o[cells] = x; return o.reshape(300, 360)
def patches(m):
    l, n = ndimage.label(m)
    for j in range(300):
        a, b = l[j, 0], l[j, -1]
        if a and b and a != b: l[l == b] = a
    k, s = np.unique(l[l > 0], return_counts=True); return l, k[np.argsort(-s)], np.sort(s)[::-1]
fs = sorted((int(re.search(r"_a(\d+)_", f)[1]), int(f[1:].split("_")[0]), f) for f in os.listdir(P) if f.endswith("_1.pt"))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
days = (120, 240, 360); fig, ax = plt.subplots(3, 2, figsize=(13, 12), constrained_layout=True); cm = plt.get_cmap("RdBu_r").copy(); cm.set_bad("0.75")
for r, (a, d, f) in enumerate([x for x in fs if x[0] in days]):
    s = torch.load(P + f, map_location="cpu", weights_only=False); sm, ss = norm.state(torch.tensor([d * 16 - 1])); x = (c.at_ocean(s["last2"][:, 6:].float())[0].double() * ss[0] + sm[0]).numpy(); m = sm[0].double().numpy()
    dS = x[3] - m[3]; dC = (x[1] - m[1]) / (nat.RHO0 * ht); salt = (x[1] - m[1]) * A
    print(f"MAP day {a}: SSS departure mean {np.average(dS, weights=A):+.3f}, 99th pct {np.percentile(dS, 99):+.2f}, max {dS.max():+.1f}; column-mean salinity departure mean {np.average(dC, weights=A * ht):+.4f}, 99th pct {np.percentile(dC, 99):+.3f}, max {dC.max():+.2f}; total column salt change {salt.sum() / 1e15:+.3f} Pg (of {(x[1] * A).sum() / 1e15:.0f})", flush=True)
    for k, (v, lim, nm) in enumerate(((dS, 4, "SSS"), (dC, 0.4, "column-mean salinity"))):
        im = ax[r, k].pcolormesh(G(v, np.nan), cmap=cm, vmin=-lim, vmax=lim); ax[r, k].set_title(f"day {a} ({str(np.datetime64('1970-01-01') + d)}): {nm} minus normal (psu)", fontsize=10); ax[r, k].set_xticks([]); ax[r, k].set_yticks([])
        fig.colorbar(im, ax=ax[r, k], shrink=0.8, extend="both")
fig.suptitle("v12 epoch 14 + v15 physics (ice heat budget), free run from 1980-04-01: departures from ACCESS-OM2's daily normal\n(colour scales differ: SSS +/-4, column +/-0.4)", fontsize=11)
fig.savefig("/scratch/pawsey0364/txs156/OM2-emulator/research/joint/figs/long_v15f_salt_maps.png", dpi=110); print("SAVED")
