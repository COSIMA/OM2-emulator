"""CICE's own formula for the heat its ice takes from the ocean (ice_therm_vertical.F90, frzmlt_bottom_lateral) against its per-step output, for January and (arg) later files:
fbot = -rhow cp chio ustar max(sst - Tf, 0), >= frzmlt; ustar = max(sqrt(|strocnT| / rhow), ustar_min); lateral: rside = m1 dT^m2 dt pi / (0.66 x 300 m), fside = -rside rho L V / dt; fhocn_ai = aice fbot + fside"""
import sys, glob, numpy as np, netCDF4
R = "/scratch/pawsey0364/txs156/OM2-emulator/rerun_step/"; F = sorted(glob.glob(R + "output00[0-3]/ice/OUTPUT/iceh_inst.*.nc")); F = [p for p in F if ".tmp" not in p]; print(len(F), F[:3])
for f in (F[0], F[2]):
    d = netCDF4.Dataset(f); d.set_auto_mask(False); print(f.split("/")[-1], sorted(k for k in d.variables if any(q in k for q in ("sst", "sss", "strocn", "frzmlt", "fhocn", "Tf", "fswthru", "aice", "vice")))); n = d["aice_1"].shape[0]; K = slice(min(200, n - 64), min(200, n - 64) + 64)
    g = lambda k, o=0: np.nan_to_num(np.where(np.abs(x := np.asarray(d[k][K.start + o:K.stop + o]).astype(float)) > 1e19, 0, x))
    fh, fz, sst, sss = g("fhocn_ai_1"), g("frzmlt_1"), g("sst_1"), g("sss_1"); tarea, uarea = np.asarray(d["tarea"][:], float), np.asarray(d["uarea"][:], float)
    sw = lambda a: (a * uarea, np.roll(a * uarea, 1, -1), np.concatenate([a[:, :1] * 0, a[:, :-1]], 1) * np.roll(uarea, 1, 0), np.roll(np.concatenate([a[:, :1] * 0, a[:, :-1]], 1) * np.roll(uarea, 1, 0), 1, -1))
    def to_u(a): a = a * tarea; e = np.roll(a, -1, -1); q = np.concatenate([a[:, 1:], a[:, -1:]], 1); return .25 * (a + e + q + np.roll(q, -1, -1)) / uarea
    best = None
    for lag in (-1,):
        a0, ai, vi = g("aice_1", -1), g("aice_1", lag), g("vicen_1", -1); vi = vi.sum(1) if vi.ndim == 4 else vi; u = to_u(ai); per = [np.where(u > 1e-3, g(k, lag) / np.maximum(u, 1e-3), 0) for k in ("strocnx_1", "strocny_1")]
        tx, ty = (.25 * sum(sw(p)) / tarea for p in per); us = np.maximum(np.sqrt(np.hypot(tx, ty) / 1026), 5e-4); dT = np.maximum(sst + .054 * sss, 0)
        for cp in (3989., 4218.):
            fb = np.maximum(-1026 * cp * .006 * us * dT, np.minimum(fz, 0)); rs = np.minimum(1.6e-6 * dT ** 1.36 * 5400 * np.pi / (.66 * 300), 1); fs = -rs * 917 * 3.3e5 * vi / 5400 / np.maximum(a0, 1e-3)
            k = np.minimum(np.where(fb + fs < 0, np.minimum(fz, 0) / np.minimum(fb + fs, -1e-9), 1), 1); y = a0 * (fb + fs) * k
            for nm, s in (("all ice", a0 > .05), ("ice > .5", a0 > .5), ("ice > .5 and water .3 C+ above freezing", (a0 > .5) & (dT > .3))):
                e = (y - fh)[s]; print(f"  chio .006, stress lag {lag}, cp {cp:.0f}, {nm}: {int(s.sum())} cell-steps, relative rms error {np.sqrt((e ** 2).mean() / (fh[s] ** 2).mean()):.3f}, mean formula {y[s].mean():.2f} CICE {fh[s].mean():.2f} W/m2, correlation {np.corrcoef(y[s], fh[s])[0, 1]:.4f}; median dT {np.median(dT[s]):.3f}")
