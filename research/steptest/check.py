"""Steptest January 1970 (Gadi PBS 186580290) against the Setonix rerun copy:
1. bit-for-bit: every field the old ocean_step_snap/flux files have, compared value by value;
2. closure, per step and cell: column change minus surface flux against the convergence of the new face fluxes
   + downslope mixing (summed over depth) + eta smoothing. Globally (south of 64N) and on the Ross shelf."""
import numpy as np
import netCDF4 as nc
NEW = "/scratch/pawsey0364/txs156/OM2-emulator/research/steptest/data"
OLD = "/scratch/pawsey0364/txs156/OM2-emulator/rerun/1970/ocean"
CP0, DT = 3992.10322329649, 5400.0
for kind in ("snap", "flux"):
    a, b = nc.Dataset(f"{OLD}/ocean_step_{kind}__1970_01.nc"), nc.Dataset(f"{NEW}/ocean_step_{kind}__1970_01.nc")
    bad, n = [], 0
    for v in a.variables:
        if a[v].ndim < 2:
            continue
        x, y = a[v][:], b[v][:]
        n += 1
        same = np.ma.allequal(x, y) and np.array_equal(np.ma.getmaskarray(x), np.ma.getmaskarray(y))
        if not same:
            bad.append((v, float(np.nanmax(np.abs(np.ma.filled(x, 0) - np.ma.filled(y, 0))))))
    print(f"{kind}: {n} fields compared; differing: {bad if bad else 'none'}", flush=True)
    extra = sorted(set(b.variables) - set(a.variables))
    print(f"   new fields in {kind}: {len(extra)}: {extra}", flush=True)
s, f, m = nc.Dataset(f"{NEW}/ocean_step_snap__1970_01.nc"), nc.Dataset(f"{NEW}/ocean_step_flux__1970_01.nc"), nc.Dataset(f"{NEW}/ocean_step_mixdownslope__1970_01.nc")
g = nc.Dataset("/software/projects/pawsey0364/txs156/OM2-emulator-data/data/ocean_grid_10.nc")
area = g["area_t"][:].filled(np.nan) if "area_t" in g.variables else f["area_t"][:].filled(np.nan)
lat, lon = g["geolat_t"][:], np.mod(g["geolon_t"][:], 360)
print("mixdownslope vars:", list(m.variables), flush=True)
K = slice(100, 196)                                   # 96 steps (6 days) to keep memory modest
def rd(ds, v):
    return np.ma.filled(ds[v][K].astype(np.float64), 0.0)
def face(tr):
    names = [v for v in f.variables if v.startswith(tr + "_") and ("flux" in v) and (v.endswith("_int_z") or v.endswith("_sigma"))]
    xs = [v for v in names if "xflux" in v]; ys = [v for v in names if "yflux" in v]
    fx = sum(rd(f, v) for v in xs); fy = sum(rd(f, v) for v in ys)
    c = np.roll(fx, 1, -1) - fx
    c[:, 1:] += fy[:, :-1] - fy[:, 1:]
    return c / area, xs + ys
lat_ok = (lat < 64)
ross = (lat <= -74) & (lon >= 160) & (lon <= 205)
for tr, scale, surf in (("temp", CP0, ["sfc_hflux_coupler", "sfc_hflux_pme", "sfc_hflux_from_runoff", "frazil_3d_int_z"]),
                        ("salt", 1.0, ["sfc_salt_flux_coupler", "sfc_salt_flux_restore"])):
    X = np.ma.filled(s[f"{tr}_int_rhodz"][K.start - 1:K.stop].astype(np.float64), np.nan)
    lhs = scale * np.diff(X, axis=0) / DT                                   # per m2 per s
    F = sum(rd(f, v) for v in surf) * (1000.0 if tr == "salt" else 1.0)
    conv, used = face(tr)
    mds = np.ma.filled(m[f"mixdownslope_{tr}"][K].astype(np.float64), 0.0).sum(1)
    eta = rd(f, f"{tr}_eta_smooth") if f"{tr}_eta_smooth" in f.variables else 0.0
    resid0 = lhs - F
    print(f"\n{tr}: face fields {len(used)}; surface {surf}", flush=True)
    for label, sel in (("global <64N", lat_ok), ("Ross shelf", ross)):
        ok = sel[None] & np.isfinite(lhs) & np.isfinite(area)[None] & (np.abs(lhs) > 0)
        r = resid0[ok]
        for fac in ((1.0, 1.0, 1.0) if tr == "temp" else (1000.0, 1000.0, 1000.0), (1.0, 1.0, 1.0)):
            pred = (fac[0] * conv + fac[1] * mds + fac[2] * eta)[ok]
            pred_face = (fac[0] * conv)[ok]
            def st(p):
                return f"corr {np.corrcoef(r, p)[0, 1]:.4f}, rms resid/rms {np.sqrt(np.mean((r - p) ** 2)) / np.sqrt(np.mean(r ** 2)):.3f}"
            print(f"  {label:12s} salt-scale {fac[0]:g}: faces only {st(pred_face)} | +downslope+eta {st(pred)}", flush=True)
            if tr == "temp":
                break
