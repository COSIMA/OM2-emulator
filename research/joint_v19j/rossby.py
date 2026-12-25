"""MOM5's Rossby radius (ocean_nphysics_util.compute_rossby_radius), rebuilt as a monthly climatology from ACCESS-OM2's
own monthly bv_freq and dht: c = sum_k dz N / pi; R = min(c/|f|, sqrt(c/(2 beta))), bounded 15-100 km (defaults; not in
this run's namelist); as MOM, Velocity%rossby_radius = umask * R (T value used at the U point of the same index)."""
import netCDF4 as nc, numpy as np, glob, torch
O = "/scratch/pawsey0364/txs156/OM2-emulator/rerun_step/"
g = nc.Dataset(O + "output000/ocean/ocean_grid.nc"); lat = g["geolat_t"][:].filled(0); kmu = g["kmu"][:].filled(0)
om = 7.292e-5; f = 2 * om * np.sin(np.deg2rad(lat)); beta = 2 * om * np.cos(np.deg2rad(lat)) / 6.371e6
def one(p):
    d = nc.Dataset(p); t = nc.num2date(d["time"][:], d["time"].units, d["time"].calendar); out = []
    for i, tt in enumerate(t):
        if 1970 <= tt.year <= 2003:
            N = d["bv_freq"][i].filled(0.0); dz = d["dht"][i].filled(0.0)
            out.append((tt.year, tt.month, (np.sqrt(np.abs(N)) if UNITS_SQ else np.abs(N)) * dz))
    return [(y, m, x.sum(0) / np.pi) for y, m, x in out], d["bv_freq"].units
import multiprocessing as mp
UNITS_SQ = "s-2" in nc.Dataset(O + "output000/ocean/ocean_month.nc")["bv_freq"].units or "^2" in nc.Dataset(O + "output000/ocean/ocean_month.nc")["bv_freq"].units
with mp.Pool(32) as pool: res = pool.map(one, sorted(glob.glob(O + "output*/ocean/ocean_month.nc")))
S = np.zeros((12, 300, 360)); n = np.zeros(12); yrs = set()
for r, units in res:
    for y, m, x in r: S[m - 1] += x; n[m - 1] += 1; yrs.add(y)
c = S / n[:, None, None]
R = np.minimum(c / (np.abs(f) + 1e-20), np.sqrt(c / (2 * beta + 1e-20))); R = np.clip(R, 15e3, 100e3) * (kmu > 0)
print("years", min(yrs), max(yrs), "months per slot", n, "bv_freq units", units, "squared?", UNITS_SQ)
for b in [(-90, -60), (-60, -30), (-10, 10), (30, 60), (60, 90)]:
    m = (lat >= b[0]) & (lat < b[1]) & (kmu > 0); print("lat", b, "c m/s %.2f" % c[0][m].mean(), "R km median %.0f" % (np.median(R[0][m]) / 1e3))
torch.save({"R": torch.tensor(R, dtype=torch.float32), "c": torch.tensor(c, dtype=torch.float32)}, "rossby_monthly.pt"); print("SAVED")
