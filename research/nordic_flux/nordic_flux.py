"""Why the Nordic and Barents Seas lose ~17 TW less heat to the atmosphere in pilot 4's free runs (test4_u00750_1981 and
test4_u00900_1981, the 8 members at dissipation 1.3e-3, ensemble mean) than in ACCESS-OM2 1981, while the teacher-forced
flux matches exactly: is it the SST (the bulk formulae on the emulator's SST, on open water, 1 - aice), and where?
Monthly means; regions by geographic latitude/longitude. Heat flux into the ocean (W/m2): negative = ocean loses heat.
Maps saved for figures (maps.npz)."""
import os, sys, glob, torch, numpy as np, xarray as xr
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
from Experiment import native_pool as pool
R = "/scratch/pawsey0364/txs156/OM2-emulator/native/freerun/"
grid = nat.Grid(pool.MONTHLY_PATH, pool.WEATHER_PATH, pool.RESTORE_TARGET_PATH)
cells = np.asarray(grid.ocean_cells); A = grid.area
with xr.open_dataset(pool.GRID_PATH) as g:
    glat = g["geolat_t"].values.ravel()[cells]; glon = (g["geolon_t"].values.ravel()[cells] + 180) % 360 - 180
acc = torch.load(R + "accessom2_1981_2005/accessom2.pt", weights_only=False)["monthly"][:12].numpy().astype(np.float64)
days = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
# the prescribed ice: monthly mean aice of 1981 (the same in ACCESS-OM2 and the emulator)
tr = torch.load(nat.NATIVE_CACHE / "train_1981.pt", weights_only=False, mmap=True)
edges = np.concatenate([[0], np.cumsum(days)]) * nat.STEPS_PER_DAY
aice = np.stack([tr["aice"][edges[m]:edges[m + 1]].float().mean(0).numpy() for m in range(12)]).astype(np.float64)
open_ = 1 - aice
norm = nat.Normalisation(torch.load(nat.NATIVE_CACHE / "normalisation.pt", weights_only=False))
mid = np.cumsum(days) - 15
_, std = norm.state(torch.tensor(nat.year_start_step(1981) + mid * nat.STEPS_PER_DAY)); std = std.numpy()   # (12, 6, N)

nordic = (glat > 66) & (glat <= 80) & (glon > -30) & (glon < 60)
regions = {"Nordic/Barents 66-80N 30W-60E": nordic,
           "  Greenland Sea/Fram 70-80N 30W-0": nordic & (glat > 70) & (glon < 0),
           "  Norwegian Sea 66-72N 10W-15E": nordic & (glat <= 72) & (glon >= -10) & (glon < 15),
           "  W Spitsbergen/N Norway 70-80N 0-20E": nordic & (glat > 70) & (glon >= 0) & (glon < 20),
           "  Barents Sea 66-80N 20-60E": nordic & (glon >= 20),
           "  Iceland/Denmark Strait 66-70N 30-10W": nordic & (glat <= 70) & (glon < -10),
           "Labrador/Irminger 50-66N 65-30W": (glat > 50) & (glat <= 66) & (glon > -65) & (glon < -30),
           "N Atlantic 45-66N 30W-10E": (glat > 45) & (glat <= 66) & (glon >= -30) & (glon < 10)}
V = {"heat col": 0, "salt col": 1, "SST": 2, "SSS": 3, "u": 4, "v": 5, "F": 6}
out = {}
for test in os.environ.get("TESTS", "test4_u00750_1981 test4_u00900_1981").split():
    ms = [torch.load(f, weights_only=False) for f in sorted(glob.glob(R + test + "/member_*.pt"))]
    ms = [m for m in ms if abs(m["dissipation"] - 0.0013) < 1e-9]
    emu = np.mean([m["monthly"][:12].numpy().astype(np.float64) for m in ms], 0)
    d = emu - acc                                                              # (12, 8, N)
    out[test] = d
    print(f"\n################ {test}: {len(ms)} members (dissipation 1.3e-3)")
    for name, s in regions.items():
        w = A[s]
        am = lambda x: (x[:, s] * w).sum(-1) / w.sum()                         # (12,) area mean
        F_tw = (d[:, 6, s] * w).sum(-1) / 1e12
        ow = am(open_)
        dsst_open = (d[:, 2, s] * open_[:, s] * w).sum(-1) / (open_[:, s] * w).sum(-1)
        print(f"\n  {name}: {s.sum()} cells, {w.sum() / 1e12:.2f} Mkm2; by month Jan..Dec")
        print("    flux error, TW              " + " ".join(f"{x:+6.1f}" for x in F_tw) + f"   | year {F_tw.mean():+.1f}")
        print("    ACCESS-OM2 flux, W/m2       " + " ".join(f"{x:+6.0f}" for x in am(acc[:, 6])))
        print("    flux error, W/m2            " + " ".join(f"{x:+6.1f}" for x in am(d[:, 6])))
        print("    SST error (open water), C   " + " ".join(f"{x:+6.2f}" for x in dsst_open))
        print("    SST error, C (all)          " + " ".join(f"{x:+6.2f}" for x in am(d[:, 2])))
        print("    open-water fraction         " + " ".join(f"{x:6.2f}" for x in ow))
        print("    heat column error, std      " + " ".join(f"{x:+6.2f}" for x in am(d[:, 0] / std[:, 0])))
        print("    SSS error, psu              " + " ".join(f"{x:+6.2f}" for x in am(d[:, 3])))
        print("    |u,v| error rms, m/s        " + " ".join(f"{x:6.3f}" for x in np.sqrt(am(d[:, 4] ** 2 + d[:, 5] ** 2))))
    # does the SST error explain the flux error, cell by cell? (open water, Nordic/Barents, all months)
    s = nordic
    x = (d[:, 2] * open_)[:, s].ravel(); y = d[:, 6][:, s].ravel(); wt = np.broadcast_to(A[s], (12, s.sum())).ravel()
    slope = (wt * x * y).sum() / (wt * x * x).sum()
    r = np.corrcoef(x, y)[0, 1]
    resid = y - slope * x
    print(f"\n  cell-by-cell, Nordic/Barents, all months: flux error vs SST error x open-water fraction: slope {slope:+.1f} W/m2 per C"
          f" (bulk formulae ~ -30 to -50), r {r:+.2f}; flux error explained {1 - (wt * resid ** 2).sum() / (wt * y ** 2).sum():.0%}")
    # where: the worst cells of the annual-mean flux error
    ann = d[:, 6].mean(0); top = np.argsort(-(ann * nordic))[:12]
    print("  worst cells, annual-mean flux error (lat,lon: W/m2, SST error C, open water, ACCESS-OM2 annual flux W/m2):")
    print("   " + "  ".join(f"{glat[i]:.0f},{glon[i]:.0f}: {ann[i]:+.0f}, {d[:, 2, i].mean():+.2f}, {open_[:, i].mean():.2f}, {acc[:, 6, i].mean():+.0f}" for i in top))
    # how much of the flux error sits where ACCESS-OM2 loses most heat (the strongest-cooling 20 % of the area)
    loss = acc[:, 6].mean(0)
    strong = nordic & (loss < np.percentile(loss[nordic], 20))
    print(f"  share of the Nordic/Barents annual flux error in its strongest-cooling 20% of cells: "
          f"{(ann[strong] * A[strong]).sum() / (ann[nordic] * A[nordic]).sum():.0%}")
np.savez("/scratch/pawsey0364/txs156/OM2-emulator/research/nordic_flux/maps.npz", glat=glat, glon=glon, area=A, aice=aice, acc=acc,
         **{k: v for k, v in out.items()})
print("\nmaps saved")
