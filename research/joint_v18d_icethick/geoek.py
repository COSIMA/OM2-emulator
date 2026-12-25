"""How much of ACCESS-OM2's daily surface current (usurf, vsurf, MOM's top level, ~1 m) is geostrophic (from its own sea
level) plus Ekman (from the surface stress MOM receives: wind over open water and the ice's stress, tau_x, tau_y)?
Per region: R^2 of the vector current against (1) geostrophic alone, (2) geostrophic + Ekman with one complex
coefficient fitted per region (an Ekman depth and turning angle), (3) the same on day-to-day changes. |lat| < 5 left out
(f -> 0). Arguments: ACCESS output folders (e.g. output040 output042)."""
import sys, glob, numpy as np, netCDF4 as nc
from multiprocessing import Pool
R = "/scratch/pawsey0364/txs156/OM2-emulator/rerun_step/"
g = nc.Dataset(R + "output000/ocean/ocean_grid.nc"); R = __import__("os").environ.get("DATA_ROOT", R); F = lambda k: np.ma.filled(g[k][:], 0).astype(np.float64).squeeze()
dxu, dyu, kmu, kmt, lat, ht, au = F("dxu"), F("dyu"), F("kmu"), F("kmt"), F("geolat_c"), F("ht"), F("area_u")
f = 2 * 7.2921e-5 * np.sin(np.deg2rad(lat)); G, RHO = 9.8, 1035.0
E = lambda a: np.roll(a, -1, -1); N = lambda a: np.concatenate([a[..., 1:, :], a[..., -1:, :]], -2)
wet = (kmu > 0) & (kmt > 0) & (E(kmt) > 0) & (N(kmt) > 0) & (N(E(kmt)) > 0)
wet[-1] = False
hu = np.minimum(np.minimum(ht, E(ht)), np.minimum(N(ht), N(E(ht))))
REG = {"Arctic >65N": (lat > 65), "N 20-65": (lat > 20) & (lat <= 65), "tropics 5-20": (np.abs(lat) >= 5) & (np.abs(lat) <= 20),
       "S 20-50": (lat < -20) & (lat >= -50), "S Ocean deep <-50": (lat < -50) & (hu > 1000), "Antarctic shelf <1000m": (lat < -60) & (hu <= 1000)}


def month(folder):
    import time; t0 = time.time()
    d = nc.Dataset(R + folder + "/ocean/ocean_daily.nc")
    t = nc.num2date(d["time"][:], d["time"].units, d["time"].calendar)
    u, v, eta = (np.ma.filled(d[k][:], 0).astype(np.float64) for k in ("usurf", "vsurf", "sea_level"))
    print(folder, 'daily read %.0fs' % (time.time() - t0), flush=True)
    tx = np.zeros_like(u); ty = np.zeros_like(u); n = np.zeros(len(t))
    for p in sorted(glob.glob(R + folder + "/ocean/ocean_step_flux__*.nc"))[:int(__import__('os').environ.get('MONTHS', '3'))]:
        s = nc.Dataset(p); ts = nc.num2date(s["time"][:], s["time"].units, s["time"].calendar)
        X, Y = np.ma.filled(s["tau_x"][:], 0), np.ma.filled(s["tau_y"][:], 0)
        key = {(q.year, q.month, q.day): i for i, q in enumerate(t)}
        for k, q in enumerate(ts):
            q2 = q - __import__("datetime").timedelta(seconds=1)      # a step's value belongs to the day it ends in
            i = key.get((q2.year, q2.month, q2.day))
            if i is not None:
                tx[i] += X[k]; ty[i] += Y[k]; n[i] += 1
        print(folder, p[-10:], 'flux read %.0fs' % (time.time() - t0), X.shape, flush=True)
    ok = n >= 15
    tx, ty = tx[ok] / n[ok, None, None], ty[ok] / n[ok, None, None]
    u, v, eta = u[ok], v[ok], eta[ok]
    dex = 0.5 * ((E(eta) - eta) + (N(E(eta)) - N(eta))) / np.maximum(dxu, 1)    # d eta/dx at the corner (B grid)
    dey = 0.5 * ((N(eta) - eta) + (N(E(eta)) - E(eta))) / np.maximum(dyu, 1)
    fs = np.where(np.abs(lat) >= 5, f, np.nan)
    ug, vg = -G / fs * dey, G / fs * dex
    ek = (tx + 1j * ty) / (RHO * fs)        # tau / (rho f): Ekman current = coefficient c x this, c = -i / H rotated
    return u, v, ug, vg, ek, [str(q)[:10] for q, o in zip(t, ok) if o][::30]


def r2(obs, pred, w):
    return 1 - (w * np.abs(obs - pred) ** 2).sum() / (w * np.abs(obs) ** 2).sum()


if __name__ == "__main__":
    with Pool(len(sys.argv[1:])) as p:
        res = p.map(month, sys.argv[1:])
    for folder, (u, v, ug, vg, ek, days) in zip(sys.argv[1:], res):
        print(f"== {folder}: {days}")
        U, Ug = u + 1j * v, ug + 1j * vg
        for name, m in REG.items():
            m = m & wet & (np.abs(lat) >= 5)
            o, gg, e = U[:, m], Ug[:, m], ek[:, m]; w = np.broadcast_to(au[m], o.shape)
            ok = np.isfinite(gg) & np.isfinite(e)
            o, gg, e, w = o[ok], gg[ok], e[ok], w[ok]
            # fit: obs = a * geo + c * ek  (a real-ish, complex least squares, area weighted)
            A = np.stack([gg, e], 1) * np.sqrt(w)[:, None]; coef = np.linalg.lstsq(A, o * np.sqrt(w), rcond=None)[0]
            pg = r2(o, gg, w); pge = r2(o, coef[0] * gg + coef[1] * e, w)
            Hek = 1 / abs(coef[1]) if abs(coef[1]) > 0 else np.inf; ang = np.degrees(np.angle(coef[1]))
            # day-to-day changes
            do, dg, de, dw = (np.diff(x, axis=0)[:, m] for x in (U, Ug, ek, np.broadcast_to(au, U.shape)))
            ok2 = np.isfinite(dg) & np.isfinite(de); do, dg, de, dw = do[ok2], dg[ok2], de[ok2], dw[ok2]
            A2 = np.stack([dg, de], 1) * np.sqrt(dw)[:, None]; c2 = np.linalg.lstsq(A2, do * np.sqrt(dw), rcond=None)[0]
            pd = r2(do, c2[0] * dg + c2[1] * de, dw)
            rms = np.sqrt((w * np.abs(o) ** 2).sum() / w.sum())
            print(f"  {name:24s} rms {rms:.3f} m/s | R2 geo {pg:+.2f}  geo+Ekman {pge:+.2f} (geo x {abs(coef[0]):.2f}, Ekman depth {Hek:.0f} m, angle {ang:+.0f}) | day-to-day R2 {pd:+.2f}", flush=True)
