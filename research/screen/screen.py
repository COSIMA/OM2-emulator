"""Screen every cell at once: for each free run, the ensemble-mean monthly departure of the heat and salt columns
from ACCESS-OM2, in z units (the normalisation's std at the cell and month), its drift (z per year, linear fit over
the months before any member went astray) and the worst cells; then whether the drift is concentrated in cells with a
small column std."""
import glob, sys
import numpy as np, torch, xarray as xr
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat, native_pool as pool
F = "/scratch/pawsey0364/txs156/OM2-emulator/native/freerun/"
RUNS = {"face_run best.pt, 1981 (kappa 1.3e-3)": ("facebest_1981", 1.3e-3), "flux pilot best.pt, 1981-1983": ("fluxpilot_1981_1983", None)}
grid = nat.Grid(pool.MONTHLY_PATH, pool.WEATHER_PATH, pool.RESTORE_TARGET_PATH)
with xr.open_dataset(pool.GRID_PATH) as g:
    lat = g["geolat_t"].values.ravel()[grid.ocean_cells]; lon = g["geolon_t"].values.ravel()[grid.ocean_cells]
    depth = None
    for name in ("ht", "depth", "deptho", "bathymetry"):
        if name in g:
            depth = g[name].values.ravel()[grid.ocean_cells]; break
    print("grid variables:", list(g.data_vars)[:30])
norm = nat.Normalisation(torch.load(nat.NATIVE_CACHE / "normalisation.pt", weights_only=False))
truth = torch.load(F + "accessom2_1981_2005/accessom2.pt", weights_only=False)
tm, tmonths = truth["monthly"].numpy(), truth["months"]
aice = None
area = grid.area
for title, (d, kappa) in RUNS.items():
    ms = [torch.load(f, weights_only=False) for f in sorted(glob.glob(F + d + "/member_*.pt"))]
    if kappa is not None:
        ms = [m for m in ms if abs(m.get("dissipation", kappa) - kappa) < 1e-9]
    months = ms[0]["months"]
    first_astray = min([m["astray_day"] for m in ms if m["astray_day"] >= 0], default=None)
    last_ok = len(months) if first_astray is None else int(np.searchsorted(months, (np.datetime64("1970-01-01") + first_astray).astype("datetime64[M]")))
    last_ok = max(last_ok - 1, 2)                            # whole months before the first member went astray
    emu = np.mean([m["monthly"].numpy()[:last_ok, :6] for m in ms], 0)              # (months, 6, N)
    idx = [int(np.where(tmonths == mo)[0][0]) for mo in months[:last_ok]]
    acc = tm[idx, :6]
    # std at mid-month
    mid = ((months[:last_ok].astype("datetime64[D]") - np.datetime64("1970-01-01")).astype(int) + 15) * nat.STEPS_PER_DAY
    _, std = norm.state(torch.from_numpy(mid))
    std = std.numpy()                                                                # (months, 6, N)
    dep = (emu - acc) / std
    t = np.arange(last_ok) / 12.0
    print(f"\n######## {title}: {len(ms)} members, {last_ok} months before the first member went astray")
    for v, vname in ((0, "heat column"), (1, "salt column"), (2, "SST"), (3, "SSS")):
        y = dep[:, v]; tc = t - t.mean()
        slope = (tc[:, None] * (y - y.mean(0))).sum(0) / (tc ** 2).sum()            # z per year
        s_phys = std[:, v].mean(0)
        order = np.argsort(-np.abs(slope))
        print(f"  {vname}: |drift| z/yr median {np.median(np.abs(slope)):.2f}, p99 {np.percentile(np.abs(slope), 99):.1f}, max {np.abs(slope).max():.1f}; "
              f"cells drifting > 20 z/yr: {(np.abs(slope) > 20).sum()}")
        print("    worst 12 (lat, lon: z/yr, final dep, std, depth):")
        for k in order[:12]:
            print(f"      {lat[k]:6.1f},{lon[k]:7.1f}: {slope[k]:+7.1f}  dep {y[-1, k]:+7.1f}  std {s_phys[k]:.2e}" + (f"  depth {depth[k]:.0f} m" if depth is not None else ""))
        dec = np.quantile(s_phys, np.linspace(0, 1, 11))
        b = np.clip(np.searchsorted(dec, s_phys, side="right") - 1, 0, 9)
        print("    by std decile (smallest first): median |drift| " + " ".join(f"{np.median(np.abs(slope[b == q])):.2f}" for q in range(10)))
        print("      share of the 100 worst cells in each decile: " + " ".join(f"{(b[order[:100]] == q).mean():.2f}" for q in range(10)))
        if depth is not None:
            dd = np.quantile(depth, np.linspace(0, 1, 6)); bd = np.clip(np.searchsorted(dd, depth, side="right") - 1, 0, 4)
            print("      share of the 100 worst by depth quintile (shallowest first): " + " ".join(f"{(bd[order[:100]] == q).mean():.2f}" for q in range(5)))
