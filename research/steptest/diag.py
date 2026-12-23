"""Why the per-step closure is poor: slopes, lags, which extra terms help, where the residual sits."""
import numpy as np
import netCDF4 as nc
NEW = "/scratch/pawsey0364/txs156/OM2-emulator/research/steptest/data"
CP0, DT = 3992.10322329649, 5400.0
s, f, m = (nc.Dataset(f"{NEW}/ocean_step_{k}__1970_01.nc") for k in ("snap", "flux", "mixdownslope"))
g = nc.Dataset("/software/projects/pawsey0364/txs156/OM2-emulator-data/data/ocean_grid_10.nc")
area = g["area_t"][:].filled(np.nan); lat = g["geolat_t"][:]; lon = np.mod(g["geolon_t"][:], 360)
K0, K1 = 100, 148
def rd(ds, v, a=K0, b=K1):
    return np.ma.filled(ds[v][a:b].astype(np.float64), 0.0)
for v in ("salt_xflux_adv_int_z", "salt_eta_smooth", "temp_eta_smooth", "sfc_salt_flux_coupler", "sfc_salt_flux_restore", "sfc_salt_flux_ice", "temp_xflux_adv_int_z"):
    if v in f.variables:
        print(v, getattr(f[v], "units", "?"), getattr(f[v], "long_name", "")[:80], flush=True)
for v in ("mixdownslope_temp", "mixdownslope_salt"):
    print(v, getattr(m[v], "units", "?"), getattr(m[v], "long_name", "")[:80], flush=True)
print("snap salt", getattr(s["salt_int_rhodz"], "units", "?"), "temp", getattr(s["temp_int_rhodz"], "units", "?"), flush=True)
def conv(tr, a=K0, b=K1, parts=None):
    names = [v for v in f.variables if v.startswith(tr + "_") and "flux" in v and (v.endswith("_int_z") or v.endswith("_sigma"))]
    if parts:
        names = [v for v in names if any(p in v for p in parts)]
    fx = sum(rd(f, v, a, b) for v in names if "xflux" in v); fy = sum(rd(f, v, a, b) for v in names if "yflux" in v)
    c = np.roll(fx, 1, -1) - fx
    c[:, 1:] += fy[:, :-1] - fy[:, 1:]
    return c / area
sel = (lat < 64) & np.isfinite(area)
ross = (lat <= -74) & (lon >= 160) & (lon <= 205)
for tr, scale, surf in (("temp", CP0, ["sfc_hflux_coupler", "sfc_hflux_pme", "sfc_hflux_from_runoff", "frazil_3d_int_z"]),
                        ("salt", 1.0, ["sfc_salt_flux_coupler", "sfc_salt_flux_restore"])):
    X = np.ma.filled(s[f"{tr}_int_rhodz"][K0 - 2:K1 + 1].astype(np.float64), np.nan)
    d = scale * np.diff(X, axis=0) / DT                     # d[0] = step K0-1 change ... ; d[1] = step K0
    lhs = d[1:-1]
    sf = 1000.0 if tr == "salt" else 1.0
    F = sum(rd(f, v) for v in surf) * sf
    C = conv(tr)
    mds = np.ma.filled(m[f"mixdownslope_{tr}"][K0:K1].astype(np.float64), 0.0).sum(1)
    eta = rd(f, f"{tr}_eta_smooth")
    print(f"\n== {tr}", flush=True)
    for name, region in (("global<64N", sel), ("Ross", ross)):
        ok = region[None] & np.isfinite(lhs)
        r = (lhs - F)[ok]
        c = C[ok]
        b = (r * c).sum() / (c * c).sum()
        print(f" {name}: slope of (dX - F) on face conv {b:.4g}; corr {np.corrcoef(r, c)[0,1]:.3f}; rms dX-F {np.sqrt(np.mean(r**2)):.3g}, rms conv {np.sqrt(np.mean(c**2)):.3g}, rms F {np.sqrt(np.mean(F[ok]**2)):.3g}, rms dX {np.sqrt(np.mean(lhs[ok]**2)):.3g}", flush=True)
        for lag, L in (("prev step", d[:-2]), ("next step", d[2:])):
            rr = (L - F)[ok]; print(f"   lag {lag}: corr {np.corrcoef(rr, c)[0,1]:.3f}", flush=True)
        res = r - c
        for nm, t in (("downslope", mds[ok]), ("eta", eta[ok])):
            if np.std(t) > 0:
                bb = (res * t).sum() / (t * t).sum()
                print(f"   residual after faces vs {nm}: slope {bb:.4g}, corr {np.corrcoef(res, t)[0,1]:.3f}, rms term {np.sqrt(np.mean(t**2)):.3g} vs rms residual {np.sqrt(np.mean(res**2)):.3g}", flush=True)
        for p in ("adv", "gm", "submeso", "ndiffuse", "sigma"):
            cp = conv(tr, parts=[p])[ok]
            print(f"   component {p}: rms {np.sqrt(np.mean(cp**2)):.3g}, corr with dX-F {np.corrcoef(r, cp)[0,1]:.3f}", flush=True)
    if tr == "temp":
        ok = sel[None] & np.isfinite(lhs)
        res = np.where(ok, lhs - F - C, np.nan)
        for lo, hi in ((-80, -60), (-60, -30), (-30, 30), (30, 64)):
            band = ok & ((lat >= lo) & (lat < hi))[None]
            print(f"   residual rms {lo}..{hi}: {np.sqrt(np.nanmean(res[band]**2)):.3g} vs signal {np.sqrt(np.nanmean((lhs-F)[band]**2)):.3g}", flush=True)
