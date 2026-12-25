"""Where does mean surface salinity change? Area-weighted SSS change since the first year (same months), split by latitude
band and by ice (cells with any ice in the year vs never), from the fuller log's monthly means. python sss_where2.py RUN"""
import os, sys, glob, torch, numpy as np, netCDF4
cells = np.flatnonzero(np.load(os.environ["OM2_RESEARCH"] + "/joint_v17_icedrag/vbound/tmask.npy").ravel())
with netCDF4.Dataset(os.environ["OM2_ROOT"] + "/rerun_step/output000/ocean/ocean_grid.nc") as g:
    lat = np.ma.filled(g["geolat_t"][:], np.nan).ravel()[cells]; ar = np.ma.filled(g["area_t"][:], 0).ravel()[cells]; ht = np.ma.filled(g["ht"][:], 0).ravel()[cells]
w = ar / ar.sum(); fs = sorted(glob.glob(f"monthly/{sys.argv[1]}/*.pt"))
M = np.stack([torch.load(f, weights_only=False)["mean"].float().numpy() for f in fs]); ny = len(fs) // 12
S = M[:12 * ny, 1].reshape(ny, 12, -1).mean(1); A = M[:12 * ny, 2].reshape(ny, 12, -1).max(1)
iced = A.max(0) > 0.05; bands = [(-90, -50), (-50, -20), (-20, 20), (20, 50), (50, 90)]
print("year  mean SSS | change (psu of global mean) by band " + " ".join(f"{a}..{b}" for a, b in bands) + " | iced  ice-free | shallow<200m")
for y in range(ny):
    d = (S[y] - S[0]) * w
    print(f"{y + 1:3d} {(S[y] * w).sum():.4f} | " + " ".join(f"{d[(lat >= a) & (lat < b)].sum():+.4f}" for a, b in bands) + f" | {d[iced].sum():+.4f} {d[~iced].sum():+.4f} | {d[ht < 200].sum():+.4f}")
