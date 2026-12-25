"""the alarm-off run: are the too-salty surface cells single or regions? patches (4 neighbours, periodic) of cells > 3 psu over normal, and of cells at the limit"""
import re, os, numpy as np, torch, fast, full, netCDF4
from pathlib import Path; from scipy import ndimage
full.npl.WEATHER_PATH = Path("/scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt"); torch.Tensor.pin_memory = lambda self, *a, **k: self
nat = full.nat; P = "/scratch/pawsey0364/txs156/OM2-emulator/native/joint_v14_long/pool/"; grid, norm, step, ice, joint, *_ = full.build(torch.device("cpu")); c = step.coupler
cells = np.asarray(grid.ocean_cells); A = c.cell_area.double().numpy(); g = netCDF4.Dataset(fast.baro.GRID); lat, lon = (np.ma.filled(g[k][:], 0).squeeze() for k in ("geolat_t", "geolon_t")); ht = joint.ht.numpy()
def G(x, f=0.0): o = np.full(300 * 360, f); o[cells] = x; return o.reshape(300, 360)
def patches(m):
    l, n = ndimage.label(m)
    for j in range(300):
        a, b = l[j, 0], l[j, -1]
        if a and b and a != b: l[l == b] = a
    k, s = np.unique(l[l > 0], return_counts=True); return l, k[np.argsort(-s)], np.sort(s)[::-1]
fs = sorted((int(re.search(r"_a(\d+)_", f)[1]), int(f[1:].split("_")[0]), f) for f in os.listdir(P) if f.endswith("_1.pt")); last = fs[-1][0]
for a, d, f in [x for x in fs if x[0] in (30, 60, 90, 120, 150, 180, 240, 300, 360) or x[0] == last]:
    s = torch.load(P + f, map_location="cpu", weights_only=False); sm, ss = norm.state(torch.tensor([d * 16 - 1])); x = (c.at_ocean(s["last2"][:, 6:].float())[0].double() * ss[0] + sm[0]).numpy(); m = sm[0].double().numpy()
    dS = x[3] - m[3]; cap = x[3] > x[1] / (nat.RHO0 * ht) + fast.SSS_ABOVE - 0.1; ic = s["ice_cur"][0, :5].sum(0).numpy()
    print(f"PATCH day {a}: ocean {100 * A[dS > 1].sum() / A.sum():.1f}% over +1 psu, {100 * A[dS > 3].sum() / A.sum():.1f}% over +3, {100 * A[dS < -1].sum() / A.sum():.1f}% under -1; under ice share of the +3 cells {100 * (ic[dS > 3] > .15).mean() if (dS > 3).any() else 0:.0f}%")
    for nm, mk in (("> +3 psu", dS > 3), ("at the limit", cap)):
        if not mk.any(): continue
        l, k, n = patches(G(mk, 0) > 0); D = G(dS)
        print(f"   {nm}: {mk.sum()} cells in {len(n)} patches; single cells {(n == 1).sum()}; share in patches of 10 or more {100 * n[n >= 10].sum() / n.sum():.0f}%; largest: " + "; ".join(f"{q} cells near {lat[l == i].mean():.0f}N {np.rad2deg(np.angle(np.exp(1j * np.deg2rad(lon[l == i])).mean())) % 360:.0f}E, mean {D[l == i].mean():+.1f}, depth {np.median(G(ht)[l == i]):.0f} m" for i, q in list(zip(k, n))[:5]), flush=True)
np.savez("/scratch/pawsey0364/txs156/OM2-emulator/research/joint/figs/long_dsss.npz", d=G(dS, np.nan), day=a, lat=lat, lon=lon, sst=G(x[2] - m[2], np.nan))
