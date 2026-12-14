"""Is ACCESS-OM2's velocity / stress at the tripole fold row sane in the rerun, and is our u -> t averaging there?"""
import numpy as np, netCDF4 as nc
import glob
D = "/scratch/pawsey0364/txs156/OM2-emulator/rerun/2005/ocean/"
files = {"flux": nc.Dataset(D + "ocean_step_flux__2005_03.nc")}
snap = [p for p in sorted(glob.glob(D + "ocean_step_*2005_03.nc")) if "flux" not in p]
if snap:
    files["snap"] = nc.Dataset(snap[0])
where = {v: k for k, d in files.items() for v in d.variables}
H, W = files["flux"]["tau_x"].shape[-2:]
for name in ("usurf", "vsurf", "tau_x", "tau_y"):
    if name not in where:
        print(f"{name}: not found"); continue
    x = np.ma.filled(files[where[name]][name][100].astype(np.float64), np.nan)          # one step, (H, W)
    print(f"\n{name}: shape {x.shape}")
    for j in (296, 297, 298, 299):
        r = x[j]
        print(f"  row {j}: ocean {np.isfinite(r).sum():3d}  zeros {int((r == 0).sum()):3d}  mean|.| {np.nanmean(np.abs(r)):.4f}")
    # the fold's mirror pairs for u-points on the top row: try i <-> W-1-i and i <-> W-2-i (B grid: u at the NE corner)
    top = x[H - 1]
    for shift, lab in ((1, "W-1-i"), (2, "W-2-i")):
        m = (W - shift - np.arange(W)) % W
        ok = np.isfinite(top) & np.isfinite(top[m])
        if ok.sum():
            same = np.corrcoef(top[ok], top[m][ok])[0, 1]
            print(f"  top row vs its mirror ({lab}): corr {same:+.3f}  (vector across the fold: expect -1; scalar +1)")
    # the row just below, which carries the real flow near the fold, against the top row
    ok = np.isfinite(x[H - 1]) & np.isfinite(x[H - 2])
    print(f"  top row vs row below: corr {np.corrcoef(x[H-1][ok], x[H-2][ok])[0,1]:+.3f}, mean|top|/mean|below| {np.nanmean(np.abs(x[H-1]))/np.nanmean(np.abs(x[H-2])):.2f}")
    # the cells that ran away
    for j, i in [(298, 338), (298, 339), (299, 336), (299, 337), (299, 22), (299, 23)]:
        corners = [x[j, i], x[j, i - 1], x[j - 1, i], x[j - 1, i - 1]]
        print(f"  t({j},{i}) u-corners NE NW SE SW: " + " ".join(f"{c:+.4f}" if np.isfinite(c) else "  land " for c in corners))
