"""v11 prototype, step 1b: the flux-form bookkeeping on ACCESS-OM2's saved 1.5-h fields. Which face convention, salt
units, time alignment and extra lateral terms (mixdownslope) close the column budget; 8 steps of January 1970"""
import numpy as np, netCDF4, itertools
R = "/scratch/pawsey0364/txs156/OM2-emulator/rerun_step/output000/ocean/"; RHO0, CP, DT = 1035.0, 3992.10322329649, 5400.0
with netCDF4.Dataset(R + "ocean_grid.nc") as g: ht = g["ht"][:].filled(0).astype(float); area = g["area_t"][:].filled(0).astype(float)
wet = ht > 0; wet[-1] = False; wet[0] = False
S = netCDF4.Dataset(R + "ocean_step_snap__1970_01.nc"); F = netCDF4.Dataset(R + "ocean_step_flux__1970_01.nc"); M = netCDF4.Dataset(R + "ocean_step_mixdownslope__1970_01.nc")
f = lambda ds, k, s: ds[k][s].filled(0).astype(float)
tf = ["adv", "gm", "submeso", "ndiffuse"]
def faces(tr, n):
    p = "temp" if tr == "T" else "salt"
    Fx = sum(f(F, f"{p}_xflux_{k}_int_z", n) for k in tf) + f(F, f"{p}_sigma_diff_xflux_int_z", n)
    Fy = sum(f(F, f"{p}_yflux_{k}_int_z", n) for k in tf) + f(F, f"{p}_sigma_diff_yflux_int_z", n)
    return Fx, Fy
res = {}
for n in range(161, 169):
    for tr in ("T", "S"):
        key = "temp_int_rhodz" if tr == "T" else "salt_int_rhodz"
        sfc = (f(F, "net_sfc_heating", n) + f(F, "frazil_3d_int_z", n) + f(F, "temp_eta_smooth", n)) / CP if tr == "T" else \
              (f(F, "sfc_salt_flux_coupler", n) + f(F, "sfc_salt_flux_ice", n) + f(F, "sfc_salt_flux_restore", n) + f(F, "salt_eta_smooth", n)) * 1000
        mds = M[("mixdownslope_temp" if tr == "T" else "mixdownslope_salt")][n].filled(0).astype(float).sum(0)
        mds = mds / CP if tr == "T" else mds * 1000
        Fx, Fy = faces(tr, n)
        for lag, xs, ys, fac, md in itertools.product((0, 1), (1, -1), (1, -1), ((1 / CP,) if tr == "T" else (1.0, 1000.0)), (0, 1)):
            dH = f(S, key, n + lag) - f(S, key, n + lag - 1) - DT * sfc - md * DT * mds
            dFx = (np.roll(Fx, xs, 1) - Fx) * xs
            dFy = ((np.vstack([np.zeros_like(Fy[:1]), Fy[:-1]]) - Fy) if ys == 1 else (Fy - np.vstack([Fy[1:], np.zeros_like(Fy[:1])])))
            div = (dFx + dFy) / np.where(area > 0, area, 1) * DT * fac
            r = (dH - div)[wet]; res.setdefault((tr, lag, xs, ys, fac, md), []).append((float((r ** 2).mean()), float((dH[wet] ** 2).mean())))
for k, v in sorted(res.items(), key=lambda kv: (kv[0][0], np.mean([a for a, _ in kv[1]]) / np.mean([b for _, b in kv[1]]))):
    print(k, f"residual {np.sqrt(np.mean([a for a, _ in v]) / np.mean([b for _, b in v])):.2%} of the change", flush=True)
