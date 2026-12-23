"""Face-scale mismatch: each cell's exposure = the largest (face scale / own scale) over its faces, the face scale as
FaceTransport has it (the mean of the two cells' scales, tendency_std x std x area) and as a harmonic mean would.
Against the drift of the heat and salt columns in face_run best.pt's 1981 free run (screen.py)."""
import glob, sys
import numpy as np, torch, xarray as xr
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat, native_pool as pool
F = "/scratch/pawsey0364/txs156/OM2-emulator/native/freerun/"
grid = nat.Grid(pool.MONTHLY_PATH, pool.WEATHER_PATH, pool.RESTORE_TARGET_PATH)
H, W = grid.mask.shape; cells = grid.ocean_cells
norm = nat.Normalisation(torch.load(nat.NATIVE_CACHE / "normalisation.pt", weights_only=False))
steps = torch.from_numpy(((np.arange(12) * 30.4 + 15).astype(int) + 4018) * nat.STEPS_PER_DAY)
_, std = norm.state(steps); std = std.numpy().mean(0)                                # (6, N) annual mean
def grid2(x):
    out = np.full(H * W, np.nan); out[cells] = x; return out.reshape(H, W)
# drift from the 1981 run
ms = [torch.load(f, weights_only=False) for f in sorted(glob.glob(F + "facebest_1981/member_*.pt"))]
ms = [m for m in ms if abs(m.get("dissipation", 1.3e-3) - 1.3e-3) < 1e-9]
truth = torch.load(F + "accessom2_1981_2005/accessom2.pt", weights_only=False)
months = ms[0]["months"][:11]; idx = [int(np.where(truth["months"] == mo)[0][0]) for mo in months]
mid = ((months.astype("datetime64[D]") - np.datetime64("1970-01-01")).astype(int) + 15) * nat.STEPS_PER_DAY
_, sm = norm.state(torch.from_numpy(mid)); sm = sm.numpy()
dep = (np.mean([m["monthly"].numpy()[:11, :6] for m in ms], 0) - truth["monthly"].numpy()[idx, :6]) / sm
t = np.arange(11) / 12; tc = t - t.mean()
with xr.open_dataset(pool.GRID_PATH) as g:
    depth = g["ht"].values.ravel()[cells]; lat = g["geolat_t"].values.ravel()[cells]; lon = g["geolon_t"].values.ravel()[cells]
for v, name in ((0, "heat"), (1, "salt")):
    scale = grid2(nat.Normalisation.__dict__ and 1.0 * std[v] * grid.area)            # tendency_std is a constant per variable: ratios don't need it
    ocean = np.isfinite(scale)
    expo_a = np.zeros((H, W)); expo_h = np.zeros((H, W))
    for shift, axis in ((1, 1), (-1, 1), (1, 0), (-1, 0)):
        nb = np.roll(scale, shift, axis)
        if axis == 0:                                   # no wrap north-south (the fold is left out here)
            if shift == 1: nb[0] = np.nan
            else: nb[-1] = np.nan
        ok = ocean & np.isfinite(nb)
        arith = np.where(ok, 0.5 * (scale + nb) / scale, 0)
        harm = np.where(ok, 2 * nb / (scale + nb), 0)
        expo_a = np.maximum(expo_a, arith); expo_h = np.maximum(expo_h, harm)
    ea, eh = expo_a.ravel()[cells], expo_h.ravel()[cells]
    y = dep[:, v]; slope = (tc[:, None] * (y - y.mean(0))).sum(0) / (tc ** 2).sum()
    worst = np.argsort(-np.abs(slope))[:100]
    print(f"\n#### {name} column")
    print(f"  exposure (largest face scale / own scale), all cells, arithmetic mean: median {np.median(ea):.2f}, p90 {np.percentile(ea, 90):.1f}, p99 {np.percentile(ea, 99):.1f}, max {ea.max():.0f}")
    print(f"  the 100 most-drifting cells: median {np.median(ea[worst]):.1f}, p10 {np.percentile(ea[worst], 10):.1f}; harmonic mean would give at most {eh[worst].max():.2f}")
    q = np.quantile(ea, np.linspace(0, 1, 11)); b = np.clip(np.searchsorted(q, ea, side="right") - 1, 0, 9)
    print("  share of the 100 most-drifting cells by exposure decile (lowest first): " + " ".join(f"{(b[worst] == k).mean():.2f}" for k in range(10)))
    print("  median |drift| z/yr by exposure decile: " + " ".join(f"{np.median(np.abs(slope[b == k])):.2f}" for k in range(10)))
    print("  faces changed by more than 10% under a harmonic mean: " + f"{(np.abs(ea - eh) / ea > 0.1).mean():.1%} of cells' worst face")
    for k in worst[:8]:
        print(f"    {lat[k]:6.1f},{lon[k]:7.1f}: drift {slope[k]:+6.1f} z/yr, exposure {ea[k]:6.1f} (harmonic {eh[k]:.2f}), depth {depth[k]:.0f} m")
