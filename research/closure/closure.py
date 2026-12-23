"""Do ACCESS-OM2's archived depth-integrated face heat fluxes (ocean_month.nc: adv + gm + submeso + ndiffuse + sigma,
east and north faces) close the column heat budget we derive from its steps (the native cache: column heat change
minus the coupled surface heat flux)? Monthly, 1981. Per cell: face-flux convergence (W/m2) against the budget's
transport (W/m2); global and Ross shelf statistics; the residual compared with frazil_3d_int_z.
    python closure.py YEAR"""
import sys
import numpy as np
import torch
import xarray as xr
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
from Experiment import native_pool as pool

YEAR = int(sys.argv[1])
MONTH = f"/scratch/pawsey0364/txs156/OM2-emulator/rerun/{YEAR}/ocean/ocean_month.nc"
COMPONENTS = ["adv", "gm", "submeso", "ndiffuse"]
grid = nat.Grid(pool.MONTHLY_PATH, pool.WEATHER_PATH, pool.RESTORE_TARGET_PATH)
oc = np.asarray(grid.ocean_cells)
with xr.open_dataset(pool.GRID_PATH) as g:
    lat = g["geolat_t"].values; lon = g["geolon_t"].values; area = g["area_t"].values if "area_t" in g else None
H, W = lat.shape
ds = xr.open_dataset(MONTH, decode_times=False)
if area is None:
    area = ds["area_t"].values
print("available heat flux vars:", sorted(v for v in ds.data_vars if v.startswith("temp_") and ("flux" in v or "_int_z" in v))[:30], flush=True)


def total(direction):
    names = [f"temp_{direction}flux_{c}_int_z" for c in COMPONENTS] + [f"temp_{direction}flux_sigma"]
    parts = {n: np.nan_to_num(ds[n].values.astype(np.float64)) for n in names if n in ds}
    print(f"  {direction}: {list(parts)}", flush=True)
    return sum(parts.values()), parts


fx, px = total("x"); fy, py = total("y")


def convergence(fx, fy):
    """(12, H, W) W/m2: east-face flux out of each cell, north-face flux out (MOM: fluxes at the cell's east/north face)."""
    c = np.roll(fx, 1, -1) - fx                       # in from the west face, out the east face (periodic in x)
    c[:, 1:] += fy[:, :-1] - fy[:, 1:]               # in from the south, out the north (the fold row's north ignored)
    c[:, -1] += fy[:, -2] * 0                        # (fold: excluded below)
    return c / area


conv = convergence(fx, fy)
frazil = np.nan_to_num(ds["frazil_3d_int_z"].values) if "frazil_3d_int_z" in ds else None
# the budget's transport: month's heat content change minus the coupled surface heat flux, from the native cache
data = torch.load(nat.NATIVE_CACHE / f"year_{YEAR}.pt", weights_only=False, mmap=True)
prev = torch.load(nat.NATIVE_CACHE / f"year_{YEAR - 1}.pt", weights_only=False, mmap=True)["state"][-1][0].double()
days = np.array([31, 28 + (YEAR % 4 == 0), 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
ends = np.cumsum(days) * nat.STEPS_PER_DAY - 1
budget = np.zeros((12, len(oc)))
start, x0 = 0, prev
for m in range(12):
    e = int(ends[m])
    x1 = data["state"][e][0].double()
    F = data["coupled"][start:e + 1][:, 0].double().sum(0) * nat.STEP_SECONDS
    budget[m] = ((x1 - x0 - F) / (days[m] * 86400)).numpy()                            # W/m2
    x0, start = x1, e + 1
arch = conv.reshape(12, -1)[:, oc]
lat_o = lat.ravel()[oc]; lon_o = np.mod(lon.ravel()[oc], 360)
keep = lat_o < 64                                                  # away from the tripolar fold and the Arctic grid
ross = (lat_o <= -74) & (lon_o >= 160) & (lon_o <= 205)


def stats(name, sel):
    a, b = arch[:, sel].ravel(), budget[:, sel].ravel()
    r = np.corrcoef(a, b)[0, 1]
    res = a - b
    print(f"{name}: {sel.sum()} cells; corr {r:.4f}; rms budget {np.sqrt(np.mean(b ** 2)):.2f} W/m2, rms residual "
          f"{np.sqrt(np.mean(res ** 2)):.2f}, mean residual {res.mean():+.3f}; residual / budget rms {np.sqrt(np.mean(res ** 2)) / np.sqrt(np.mean(b ** 2)):.1%}", flush=True)
    if frazil is not None:
        fz = frazil.reshape(12, -1)[:, oc][:, sel].ravel()
        res2 = res - fz; res3 = res + fz
        print(f"    with frazil: residual - frazil rms {np.sqrt(np.mean(res2 ** 2)):.2f}, residual + frazil rms {np.sqrt(np.mean(res3 ** 2)):.2f}", flush=True)


stats("global (south of 64N)", keep)
stats("Ross shelf", ross)
for m in (0, 6):
    a, b = arch[m, keep], budget[m, keep]
    print(f"  month {m + 1}: corr {np.corrcoef(a, b)[0, 1]:.4f}", flush=True)
for name, sel in (("global (south of 64N)", keep), ("Ross shelf", ross)):
    a, b = arch[:, sel].mean(0), budget[:, sel].mean(0)          # annual means per cell
    res = a - b
    print(f"annual {name}: corr {np.corrcoef(a, b)[0, 1]:.4f}; rms budget {np.sqrt(np.mean(b ** 2)):.2f}, rms residual {np.sqrt(np.mean(res ** 2)):.2f} W/m2; "
          f"region-mean budget {np.average(b, weights=area.ravel()[oc][sel]):+.2f}, archived {np.average(a, weights=area.ravel()[oc][sel]):+.2f}", flush=True)
print("face conventions (annual-mean per-cell corr, rms residual), global | Ross:", flush=True)
for sx in (0, 1, -1):
    for sy in (0, 1, -1):
        fxs, fys = np.roll(fx, sx, -1), np.roll(fy, sy, -2)
        c = convergence(fxs, fys).reshape(12, -1)[:, oc]
        out = []
        for sel in (keep, ross):
            a, b = c[:, sel].mean(0), budget[:, sel].mean(0)
            out.append(f"{np.corrcoef(a, b)[0, 1]:.3f}/{np.sqrt(np.mean((a - b) ** 2)):.1f}")
        print(f"  shift x {sx:+d}, y {sy:+d}: " + " | ".join(out), flush=True)
