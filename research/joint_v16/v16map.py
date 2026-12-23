"""the alarm-off run: are the too-salty surface cells single or regions? patches (4 neighbours, periodic) of cells > 3 psu over normal, and of cells at the limit"""
import re, os, numpy as np, torch, fast, full, netCDF4
from pathlib import Path; from scipy import ndimage
full.npl.WEATHER_PATH = Path("/scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt"); torch.Tensor.pin_memory = lambda self, *a, **k: self
nat = full.nat; P = "/scratch/pawsey0364/txs156/OM2-emulator/native/joint_v16_long/pool/"; grid, norm, step, ice, joint, *_ = full.build(torch.device("cpu")); c = step.coupler
cells = np.asarray(grid.ocean_cells); A = c.cell_area.double().numpy(); g = netCDF4.Dataset(fast.baro.GRID); lat, lon = (np.ma.filled(g[k][:], 0).squeeze() for k in ("geolat_t", "geolon_t")); ht = joint.ht.numpy()
def G(x, f=0.0): o = np.full(300 * 360, f); o[cells] = x; return o.reshape(300, 360)
def patches(m):
    l, n = ndimage.label(m)
    for j in range(300):
        a, b = l[j, 0], l[j, -1]
        if a and b and a != b: l[l == b] = a
    k, s = np.unique(l[l > 0], return_counts=True); return l, k[np.argsort(-s)], np.sort(s)[::-1]
fs = sorted((int(re.search(r"_a(\d+)_", f)[1]), int(f[1:].split("_")[0]), f) for f in os.listdir(P) if f.endswith("_e23_1.pt"))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
days = (360, 1080, 1380, 1740); fig, ax = plt.subplots(4, 3, figsize=(18, 15), constrained_layout=True); cm = plt.get_cmap("RdBu_r").copy(); cm.set_bad("0.75"); cs = plt.get_cmap("magma_r").copy(); cs.set_bad("0.75")
for r, (a, d, f) in enumerate([x for x in fs if x[0] in days]):
    s = torch.load(P + f, map_location="cpu", weights_only=False); sm, ss = norm.state(torch.tensor([d * 16 - 1])); z = c.at_ocean(s["last2"][:, 6:].float())[0].double(); x = (z * ss[0] + sm[0]).numpy(); m = sm[0].double().numpy()
    uv = torch.maximum(z[4].abs(), z[5].abs()).numpy()
    print(f"MAP day {a}: SSS dep mean {np.average(x[3] - m[3], weights=A):+.3f} 99% {np.percentile(x[3] - m[3], 99):+.2f}; SST dep mean {np.average(x[2] - m[2], weights=A):+.3f} 99% {np.percentile(x[2] - m[2], 99):+.2f}; current |z| 99.9% {np.percentile(uv, 99.9):.1f}, cells > 5: {(uv > 5).sum()}", flush=True)
    for k, (v, lim, nm, cmap, lo) in enumerate(((x[3] - m[3], 4, "SSS minus normal (psu)", cm, None), (x[2] - m[2], 4, "SST minus normal (C)", cm, None), (uv, 10, "current departure, larger of |u|,|v| (typical departures)", cs, 0))):
        im = ax[r, k].pcolormesh(G(v, np.nan), cmap=cmap, vmin=-lim if lo is None else lo, vmax=lim); ax[r, k].set_title(f"day {a} ({str(np.datetime64('1970-01-01') + d)}): {nm}", fontsize=10); ax[r, k].set_xticks([]); ax[r, k].set_yticks([])
        fig.colorbar(im, ax=ax[r, k], shrink=0.8, extend="both" if lo is None else "max")
fig.suptitle("v15 bare epoch 23 weights + v16 column mixing, free run from 1980-04-01 (no alarm): departures from ACCESS-OM2's daily normal", fontsize=12)
fig.savefig("/scratch/pawsey0364/txs156/OM2-emulator/research/joint/figs/long_v16_maps.png", dpi=100); print("SAVED")
