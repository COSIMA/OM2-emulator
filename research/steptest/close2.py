"""Closure with flux record k paired to the snapshot change X[k+1] - X[k] (diag.py: corr 1.000 at that lag), salt
terms (face, downslope, eta smoothing, surface) x 1000 (tracer in kg/kg in the diagnostics; content in psu kg/m2)."""
import numpy as np
import netCDF4 as nc
NEW = "/scratch/pawsey0364/txs156/OM2-emulator/research/steptest/data"
CP0, DT = 3992.10322329649, 5400.0
s, f, m = (nc.Dataset(f"{NEW}/ocean_step_{k}__1970_01.nc") for k in ("snap", "flux", "mixdownslope"))
g = nc.Dataset("/software/projects/pawsey0364/txs156/OM2-emulator-data/data/ocean_grid_10.nc")
area = g["area_t"][:].filled(np.nan); lat = g["geolat_t"][:]; lon = np.mod(g["geolon_t"][:], 360)
K0, K1 = 100, 196
def rd(ds, v):
    return np.ma.filled(ds[v][K0:K1].astype(np.float64), 0.0)
def conv(tr):
    names = [v for v in f.variables if v.startswith(tr + "_") and "flux" in v and (v.endswith("_int_z") or v.endswith("_sigma"))]
    fx = sum(rd(f, v) for v in names if "xflux" in v); fy = sum(rd(f, v) for v in names if "yflux" in v)
    c = np.roll(fx, 1, -1) - fx
    c[:, 1:] += fy[:, :-1] - fy[:, 1:]
    return c / area
regions = {"global <64N": (lat < 64), "Ross shelf": (lat <= -74) & (lon >= 160) & (lon <= 205),
           "Weddell shelf": (lat <= -70) & ((lon >= 300) | (lon <= 10)), "Arctic >64N": lat >= 64,
           "Persian Gulf": (lat > 24) & (lat < 30) & (lon > 48) & (lon < 57)}
for tr, scale, sf, surf in (("temp", CP0, 1.0, ["sfc_hflux_coupler", "sfc_hflux_pme", "sfc_hflux_from_runoff", "frazil_3d_int_z"]),
                            ("salt", 1.0, 1000.0, ["sfc_salt_flux_coupler", "sfc_salt_flux_restore"])):
    X = np.ma.filled(s[f"{tr}_int_rhodz"][K0:K1 + 1].astype(np.float64), np.nan)
    lhs = scale * np.diff(X, axis=0) / DT
    F = sum(rd(f, v) for v in surf) * sf
    C = conv(tr) * sf
    mds = np.ma.filled(m[f"mixdownslope_{tr}"][K0:K1].astype(np.float64), 0.0).sum(1) * sf
    eta = rd(f, f"{tr}_eta_smooth") * sf
    print(f"\n== {tr} (W/m2 or psu kg/m2/s): residual rms as a fraction of (dX - F) rms", flush=True)
    for name, reg in regions.items():
        ok = reg[None] & np.isfinite(lhs) & np.isfinite(area)[None] & (lhs != 0)
        r = (lhs - F)[ok]
        def frac(p):
            return np.sqrt(np.mean((r - p[ok]) ** 2)) / np.sqrt(np.mean(r ** 2))
        print(f"  {name:14s} faces {frac(C):.4f} | +downslope {frac(C + mds):.4f} | +downslope+eta {frac(C + mds + eta):.6f}  "
              f"(rms signal {np.sqrt(np.mean(r**2)):.3g}, downslope {np.sqrt(np.mean(mds[ok]**2)):.3g}, eta {np.sqrt(np.mean(eta[ok]**2)):.3g})", flush=True)
