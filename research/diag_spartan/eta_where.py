"""Where does the global mean sea level go? From the fuller log's monthly means: area-weighted mean eta, the change since
the first month split by latitude band, and the number of cells within 2% of the eta cap (min(ht/2, 10 m)).
python eta_where.py RUN"""
import os, sys, glob, torch, numpy as np, netCDF4
cells = np.flatnonzero(np.load(os.environ["OM2_RESEARCH"] + "/joint_v17_icedrag/vbound/tmask.npy").ravel())
with netCDF4.Dataset(os.environ["OM2_ROOT"] + "/rerun_step/output000/ocean/ocean_grid.nc") as g:
    lat = np.ma.filled(g["geolat_t"][:], np.nan).ravel()[cells]; ar = np.ma.filled(g["area_t"][:], 0).ravel()[cells]
    ht = np.ma.filled(g["ht"][:], 0).ravel()[cells]
w = ar / ar.sum(); cap = np.minimum(ht / 2, 10.0)
bands = [(-90, -50), (-50, -20), (-20, 20), (20, 50), (50, 90)]
fs = sorted(glob.glob(f"monthly/{sys.argv[1]}/*.pt")); m0 = torch.load(fs[0], weights_only=False)
print("keys:", {k: (v.shape if hasattr(v, "shape") else v) for k, v in m0.items()}) if len(sys.argv) > 2 else None
e0 = m0["mean"].float().numpy()[3]
print("month   mean eta | change by band (m of global mean): " + " ".join(f"{a}..{b}" for a, b in bands) + " | near cap: high low | shallow(<100 m) part")
for f in fs[::6]:
    m = torch.load(f, weights_only=False); e = m["mean"].float().numpy()[3]; de = (e - e0) * w
    nb = [de[(lat >= a) & (lat < b)].sum() for a, b in bands]
    print(f"{m['month']} {(e * w).sum():+.4f} | " + " ".join(f"{x:+.4f}" for x in nb) + f" | {(e > 0.98 * cap).sum()} {(e < -0.98 * cap).sum()} | {de[ht < 100].sum():+.4f}")
