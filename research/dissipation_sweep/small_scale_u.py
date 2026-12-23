"""Where the free runs' excess small-scale velocity sits: month-12 (and month 6) maps of u and v minus their 5x5
ocean-cell box mean (about < 500 km), energy per region, emulator (member mean of energy) / ACCESS-OM2. Pilot 1's
network (sweep2 at 1.3e-3) against pilot 2's 900- and 1,200-update networks. Also the cells holding most of the excess."""
import sys, glob, torch, numpy as np, xarray as xr
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
from Experiment import native_pool as pool
R = "/scratch/pawsey0364/txs156/OM2-emulator/native/freerun/"
grid = nat.Grid(pool.MONTHLY_PATH, pool.WEATHER_PATH, pool.RESTORE_TARGET_PATH)
H, W = grid.mask.shape
cells = np.asarray(grid.ocean_cells); a = grid.area
with xr.open_dataset(pool.GRID_PATH) as g:
    lat = g["geolat_t"].values.ravel()[cells]; lon = g["geolon_t"].values.ravel()[cells]
mask = grid.mask.astype(float)

def box(x):          # (..., H, W) masked 5x5 mean, periodic in longitude, edge rows clipped
    s = np.zeros_like(x); n = np.zeros_like(mask)
    for di in range(-2, 3):
        for dj in range(-2, 3):
            rs = slice(max(di, 0), H + min(di, 0)); rd = slice(max(-di, 0), H + min(-di, 0))
            s[..., rd, :] += np.roll(x * mask, -dj, -1)[..., rs, :]
            n[rd, :] += np.roll(mask, -dj, -1)[rs, :]
    return s / np.maximum(n, 1)

def small(x):        # (..., N) -> (..., N) small-scale part
    full = np.zeros(x.shape[:-1] + (H * W,)); full[..., cells] = x
    full = full.reshape(x.shape[:-1] + (H, W))
    return (full - box(full)).reshape(x.shape[:-1] + (-1,))[..., cells]

regions = {"S of 50S": lat < -50, "50S-15S": (lat >= -50) & (lat < -15), "15S-15N": abs(lat) < 15,
           "15N-50N": (lat >= 15) & (lat < 50), "50N-80N": (lat >= 50) & (lat < 80), "N of 80N": lat >= 80}
acc = torch.load(R + "accessom2_1981_2005/accessom2.pt", weights_only=False)["monthly"][:12].numpy()
sets = {"pilot 1 (sweep2 1.3e-3)": ("sweep2_u01200_1981", 1.3e-3), "pilot 2 u900": ("test2_u00900_1981", None),
        "pilot 2 u1200": ("test2_u01200_1981", None)}
for mo in (5, 11):
    ea = small(acc[mo, [4, 5]]) ** 2                                      # (2, N)
    print(f"\n=== month {mo + 1}: small-scale energy / ACCESS-OM2 by region (u, v); ACCESS-OM2 share of the global total in []")
    print(f"  {'':26s}" + "".join(f"{r:>16s}" for r in regions) + f"{'global':>14s}")
    print(f"  {'ACCESS-OM2 share':26s}" + "".join(f"{(ea[0, s] * a[s]).sum() / (ea[0] * a).sum():>16.2f}" for s in regions.values()))
    for name, (d, k) in sets.items():
        ms = [torch.load(f, weights_only=False) for f in sorted(glob.glob(R + d + "/member_*.pt"))]
        ms = [m for m in ms if k is None or abs(m["dissipation"] - k) < 1e-9]
        X = np.stack([m["monthly"][mo, [4, 5]].numpy() for m in ms])      # (M, 2, N)
        e = (small(X) ** 2).mean(0)
        row = "".join(f"{(e[0, s] * a[s]).sum() / (ea[0, s] * a[s]).sum():>8.1f}{(e[1, s] * a[s]).sum() / (ea[1, s] * a[s]).sum():>8.1f}" for s in regions.values())
        print(f"  {name + f' ({len(ms)})':26s}" + row + f"{(e[0] * a).sum() / (ea[0] * a).sum():>7.1f}{(e[1] * a).sum() / (ea[1] * a).sum():>7.1f}")
        if mo == 11:
            ex = ((e[0] + e[1]) - (ea[0] + ea[1])) * a
            top = np.argsort(-ex)[:8]
            share = ex[top].sum() / max(ex.sum(), 1e-30)
            print(f"      top excess cells (lat, lon: emulator rms / ACCESS-OM2 rms, m/s), {share:.0%} of the excess in these 8: "
                  + "  ".join(f"{lat[i]:.0f},{lon[i]:.0f}: {np.sqrt(e[0, i] + e[1, i]):.2f}/{np.sqrt(ea[0, i] + ea[1, i]):.2f}" for i in top))
            n_cells = int(np.searchsorted(np.cumsum(np.sort(np.clip(ex, 0, None))[::-1]) / np.clip(ex, 0, None).sum(), 0.5)) + 1
            print(f"      half of the excess is in the top {n_cells} of {len(cells)} cells")
