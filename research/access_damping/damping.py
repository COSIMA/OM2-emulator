"""How fast does ACCESS-OM2 itself damp column heat and salt anomalies, cell by cell? (The emulator's rate to aim for:
the transport pilot's restoring loss took the emulator to a median -1.6/yr; its forced response goes as F / lambda.)
1970-1981, non-overlapping 30-day blocks (~145). Anomaly a: the daily column (heat J/m2, salt kg/m2) minus the
normalisation's fitted mean (the emulator's own climatology), on the day before each block. Per cell:
  total      lambda = -365/30 ln(1 + s),  s the slope of the block's anomaly change on a          (all processes)
  transport  lambda_T = -365/30 s_T,      s_T the slope of the block's transport (targets, minus its calendar-month
             mean) on a                                                                          (the network's part)
(lambda > 0 damps; per year.) Also the lag-1 autocorrelation of block-mean anomalies."""
import sys
import numpy as np
import torch
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
from Experiment import native_pool as pool
import xarray as xr

torch.set_num_threads(16)
D = nat.STEPS_PER_DAY
years = list(range(1970, 1982))
norm = nat.Normalisation(torch.load(nat.NATIVE_CACHE / "normalisation.pt", weights_only=False))
grid = nat.Grid(pool.MONTHLY_PATH, pool.WEATHER_PATH, pool.RESTORE_TARGET_PATH)
cols, trans = [], []
for y in years:
    x = torch.load(nat.NATIVE_CACHE / f"train_{y}.pt", weights_only=False, mmap=True)["daily"]
    days = torch.arange(x.shape[0]) + nat.year_start_step(y) // D
    for k in range(0, len(days), 64):
        mean, _ = norm.state(days[k:k + 64] * D + D // 2 - 1)
        cols.append((x[k:k + 64, :2].double() - mean[:, :2]).float())
    trans.append(torch.load(f"/scratch/pawsey0364/txs156/OM2-emulator/research/transport_pilot/targets_{y}.pt", weights_only=False)["transport"])
    print(y, flush=True)
a = torch.cat(cols).double()                         # (days, 2, N) anomaly
T = torch.cat(trans).double()                        # (days, 2, N) transport per day
day0 = nat.year_start_step(1970) // D
n = (a.shape[0] - 1) // 30
starts = 1 + 30 * torch.arange(n - 1)                 # day index; a[start-1] is the anomaly before the block
a0 = a[starts - 1]                                    # (n, 2, N)
a1 = a[starts + 29]
Tb = torch.stack([T[s:s + 30].sum(0) for s in starts.tolist()])
dates = np.datetime64("1970-01-01") + (starts.numpy() + 15).astype("timedelta64[D]")
month = torch.tensor(dates.astype("datetime64[M]").astype(int) % 12)
for m in range(12):
    sel = month == m
    Tb[sel] -= Tb[sel].mean(0)


def slope(yv, xv):
    xc, yc = xv - xv.mean(0), yv - yv.mean(0)
    s = (xc * yc).sum(0) / (xc ** 2).sum(0)
    r = yc - s * xc
    se = (r.pow(2).sum(0) / (len(xv) - 2) / (xc ** 2).sum(0)).sqrt()
    return s, se


s, se = slope(a1 - a0, a0)
lam = -365 / 30 * torch.log1p(s.clamp(min=-0.999))
sT, seT = slope(Tb, a0)
lamT = -365 / 30 * sT
bm = torch.stack([a[s_:s_ + 30].mean(0) for s_ in starts.tolist()])
bm = bm - bm.mean(0)
r1 = (bm[1:] * bm[:-1]).sum(0) / (bm ** 2).sum(0)
with xr.open_dataset(pool.GRID_PATH) as g:
    lat = g["geolat_t"].values.ravel()[grid.ocean_cells]; lon = np.mod(g["geolon_t"].values.ravel()[grid.ocean_cells], 360)
sites = {"Ross shelf": (lat <= -74) & (lon >= 160) & (lon <= 205), "Persian Gulf": (lat > 24) & (lat < 30) & (lon > 48) & (lon < 57),
         "Southern Ocean 50-65S": (lat < -50) & (lat > -65), "tropics 20S-20N": np.abs(lat) < 20, "north of 50N": lat > 50}
for v, name in enumerate(["heat", "salt"]):
    L, LT, R = lam[v].numpy(), lamT[v].numpy(), r1[v].numpy()
    sig = (np.abs(sT[v] / seT[v]) > 2).numpy()
    q = lambda z: " / ".join(f"{np.nanpercentile(z, p):+.2f}" for p in (10, 50, 90))
    print(f"\n{name}: total damping /yr p10/50/90 {q(L)}; transport only {q(LT)} (|t|>2 at {sig.mean():.0%}; "
          f"transport amplifying, lambda_T<0 and |t|>2, at {(sig & (LT < 0)).mean():.1%}); lag-1 (30 d) autocorr median {np.nanmedian(R):.2f}", flush=True)
    for k, sel in sites.items():
        print(f"   {k:22s} total {np.nanmedian(L[sel]):+.2f}  transport {np.nanmedian(LT[sel]):+.2f}  autocorr {np.nanmedian(R[sel]):.2f}  ({sel.sum()} cells)", flush=True)
torch.save({"lambda": lam.float(), "lambda_transport": lamT.float(), "se_transport": (365 / 30 * seT).float(), "autocorr30": r1.float(),
            "lat": lat, "lon": lon}, "/scratch/pawsey0364/txs156/OM2-emulator/research/access_damping/damping.pt")
print("saved", flush=True)
