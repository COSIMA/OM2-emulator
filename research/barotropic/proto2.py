"""Prototype of MOM5's barotropic step (2026-12-21): B grid, 80 substeps of 67.5 s a 1.5 h step, predictor-corrector gamma 0.2,
semi-implicit Coriolis, as ocean_barotropic.F90's pred_corr_tropic_depth_bgrid, plus the bottom drag (implicit, quadratic).
argv: year month. (1) a 3 m bump in the cells that failed in v12: how fast gravity flattens it. (2) a month driven by
ACCESS-OM2's own wind stress and fresh water, both as departures from the month's mean (the mean balances the density-driven part, which
is not modelled here), from rest: its sea level against ACCESS-OM2's departures, after 8 days' spin-up."""
import sys, time, numpy as np, torch, netCDF4
R = "/scratch/pawsey0364/txs156/OM2-emulator/"; y, m = int(sys.argv[1]), int(sys.argv[2]); torch.set_num_threads(16); t0 = time.time()
g = netCDF4.Dataset(R + "rerun_step/output000/ocean/ocean_grid.nc")
if m == 1: print("GRID", list(g.variables))
F = lambda k: torch.from_numpy(np.ma.filled(g[k][:], 0).astype(np.float64)).squeeze()
ht, hu, dxu, dyu, at, cd = (F(k) for k in ("ht", "hu", "dxu", "dyu", "area_t", "drag_coeff"))
latu = F("geolat_c"); dxt, dyt = F("dxt"), F("dyt")
mir = lambda r: torch.roll(r.flip(-1), -1)        # the top row's velocity points lie on the fold: i is the same point as W - 2 - i
if m == 1: print("FOLD largest difference between a top-row point and its mirror:", {k: float((a[-1] - mir(a[-1])).abs().max()) for k, a in (("hu", hu), ("dxu", dxu), ("dyu", dyu), ("cd", cd), ("lat", latu))})
for a in (dxu, dyu, cd, latu): a[-1] = 0.5 * (a[-1] + mir(a[-1]))
hu[-1] = torch.minimum(hu[-1], mir(hu[-1]))
RHO, G, NS = 1035.0, 9.8, 80; DT = 5400.0 / NS; GAM = 0.2
tm, um = (ht > 0).double(), (hu > 0).double(); f = 2 * 7.2921e-5 * torch.sin(torch.deg2rad(latu))
c1 = 0.5 * DT * f; c2 = 1 / (1 + c1 ** 2); rdx, rdy = um / dxu.clamp_min(1), um / dyu.clamp_min(1); ra = tm / at.clamp_min(1); hs = hu.clamp_min(1.0)
up = lambda a: torch.cat([a[1:], a[-1:].flip(-1)])                       # the row north; across the fold the mirror
e1 = lambda a: torch.roll(a, -1, 1); w1 = lambda a: torch.roll(a, 1, 1); s1 = lambda a: torch.cat([torch.zeros_like(a[:1]), a[:-1]])
def div(U, V):
    a = U * dyu; b = V * dxu; a = 0.5 * (a + s1(a)); b = 0.5 * (b + w1(b)); return (a - w1(a) + b - s1(b)) * ra
k_ = tm * 0.05 * 2 * dxt * dyt / (dxt + dyt).clamp_min(1); av = lambda a, b: 0.5 * (a + b)          # MOM's smoothing of eta, once a 1.5 h step
ke = 5400 * tm * e1(tm) * av(k_, e1(k_)) * av(dyt, e1(dyt)) / av(dxt, e1(dxt)).clamp_min(1); kn = 5400 * tm * up(tm) * av(k_, up(k_)) * av(dxt, up(dxt)) / av(dyt, up(dyt)).clamp_min(1)
def smooth(x):
    a, b = ke * (e1(x) - x), kn * (up(x) - x); return x + (a - w1(a) + b - s1(b)) * ra
def step(eta, U, V, tx, ty, q):      # U, V kg/m/s; eta m; q kg/m2/s; the step's end
    for _ in range(NS):
        p = RHO * G * (eta + GAM * DT / RHO * (q - div(U, V))); n = up(p); pe, ne = e1(p), e1(n)
        X = tx - hu * 0.5 * (pe + ne - p - n) * rdx; Y = ty - hu * 0.5 * (n + ne - p - pe) * rdy
        a = U + DT * (0.5 * f * V + X); b = V + DT * (-0.5 * f * U + Y); U1 = c2 * (a + c1 * b); V1 = c2 * (b - c1 * a)
        r = 1 + DT * cd / hs * torch.sqrt((U1 * U1 + V1 * V1) / (RHO * hs) ** 2 + 0.05 ** 2)
        U, V = U1 / r * um, V1 / r * um; eta = eta + DT / RHO * (q - div(U, V)) * tm
    return eta, U, V
Z = torch.zeros_like(ht)
if m == 1:
    for c in ((236, 186), (249, 246), (274, 157), (299, 145), (248, 245), (276, 153), (138, 229)):
        for nm in ("gravity", "gravity + smoothing"):
            s = (Z.clone(), Z, Z); s[0][c] = 3.0; v0 = float((s[0] * at).sum()); o = []
            for k in range(16):
                s = step(*s, Z, Z, Z); s = s if nm == "gravity" else (smooth(s[0]), s[1], s[2]); o.append(float(s[0][c]))
            print(f"BUMP 3 m at {c}, {float(ht[c]):.0f} m deep, {nm}: {o[0]:+.2f}, {o[1]:+.2f}, {o[3]:+.2f} m after 1.5, 3, 6 h; largest in hours 12-24 {max(map(abs, o[8:])):.2f}; anywhere at 24 h {float(s[0].abs().max()):.2f}; volume kept to {abs(float((s[0] * at).sum()) / v0 - 1):.0e}", flush=True)
O = R + f"rerun/{y}/ocean/"; fl, sn = netCDF4.Dataset(O + f"ocean_step_flux__{y}_{m:02d}.nc"), netCDF4.Dataset(O + f"ocean_step_snap__{y}_{m:02d}.nc")
def rd(d, k): return torch.from_numpy(np.ma.filled(d[k][:], 0).astype(np.float64))
mo = netCDF4.Dataset(O + "ocean_month.nc"); pa = np.ma.filled(mo["patm_t"][m - 1], np.nan); w = tm.numpy() > 0; print("PATM monthly mean, sd over the ocean, Pa:", np.nanmean(pa[w]), np.nanstd(pa[w]), flush=True)
tx, ty, q, eta = rd(fl, "tau_x"), rd(fl, "tau_y"), rd(fl, "pme_river"), rd(sn, "eta_t"); print(f"read in {time.time() - t0:.0f} s", flush=True)
A = eta - eta.mean(0); tx, ty, q = (a - a.mean(0) for a in (tx, ty, q)); s = (Z.clone(), Z, Z); n = len(A); P = torch.empty_like(A)
for k in range(n): s = step(*s, tx[k], ty[k], q[k]); s = (smooth(s[0]), s[1], s[2]); P[k] = s[0]
print(f"{n} steps in {time.time() - t0:.0f} s; finite {bool(torch.isfinite(P).all())}")
P, B = P[128:], A[128:]; t = torch.arange(len(B)).double(); t = (t - t.mean()) / t.std(unbiased=False)
det = lambda a: a - a.mean(0) - (a * t[:, None, None]).mean(0) * t[:, None, None]      # the slow part (heat, density) out
lat = F("geolat_t"); P, B = det(P), det(B)
for name, k in (("all", ht > 0), ("deep > 1000 m", ht > 1000), ("shelf < 200 m", (ht > 0) & (ht < 200)), ("Arctic shelf", (ht > 0) & (ht < 200) & (lat > 60)), ("tropics", (ht > 0) & (lat.abs() < 20)), ("> 40 deg", (ht > 0) & (lat.abs() > 40))):
    a, b = P[:, k], B[:, k]; r = (a * b).sum(0) / (a.norm(dim=0) * b.norm(dim=0)).clamp_min(1e-9); W = at[k]
    rm = lambda x: float(((x ** 2).mean(0) * W).sum() / W.sum()) ** 0.5 * 100
    print(f"MONTH {y}-{m:02d} {name}: ACCESS's variability {rm(b):.2f} cm, prototype's {rm(a):.2f}, error {rm(a - b):.2f} cm; median correlation {float(r.median()):.2f}, variance explained {100 * (1 - (rm(a - b) / rm(b)) ** 2):.0f}%", flush=True)
