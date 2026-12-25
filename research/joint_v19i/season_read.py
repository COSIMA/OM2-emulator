import sys, os, numpy as np, torch, netCDF4
R = "/scratch/pawsey0364/txs156/OM2-emulator/"; G = netCDF4.Dataset(R + "rerun_step/output000/ocean/ocean_grid.nc"); F = lambda k: torch.from_numpy(np.ma.filled(G[k][:], 0).astype(np.float64)).squeeze()
tm = torch.from_numpy(np.flatnonzero(np.load("vbound/tmask.npy").ravel())); ht, lat, latc, dxu, dyu, hu, at = (F(k) for k in ("ht", "geolat_t", "geolat_c", "dxu", "dyu", "hu", "area_t")); la, A = lat.view(-1)[tm], at.view(-1)[tm]; H = ht.view(-1)[tm]
def grid(x): o = torch.zeros(300 * 360, dtype=torch.float64); o[tm] = x; return o.view(300, 360)
aw = lambda x, k: float((x[k] * A[k]).sum() / A[k].sum()); f = 2 * 7.2921e-5 * torch.sin(torch.deg2rad(latc)); cor = lambda a, b: float(((a - a.mean()) * (b - b.mean())).mean() / (a.std() * b.std()))
e1 = lambda a: torch.roll(a, -1, 1); up = lambda a: torch.cat([a[1:], a[-1:].flip(1)])
def geo(eta):      # surface geostrophic flow at the corners (m/s) from a height field
    e = grid(eta); n = up(e); ex = 0.5 * (e1(e) + e1(n) - e - n) / dxu.clamp_min(1); ey = 0.5 * (n + e1(n) - e - e1(e)) / dyu.clamp_min(1); s = 9.8 / f; return torch.stack([(-s * ey).view(-1)[tm], (s * ex).view(-1)[tm]])
wet = (hu.view(-1)[tm] > 0); inner = grid(torch.ones(len(tm)).double()); inner = (inner * e1(inner) * up(inner) * e1(up(inner))).view(-1)[tm] > 0; ok = wet & inner & (grid(la).view(-1)[tm] < 88) & (tm // 360 < 297)
for date, sea in (("1995-06-15", "MELT"), ("1995-11-01", "FREEZE")):
    r = {k: torch.load(R + f"native/logs/season_{date}_{k}.pt") for k in ("ctl", "nowater", "double", "noheat")}; c = r["ctl"]; ic = c["cover"] > 0.15
    for nm, k in (("Arctic ice", ic & (la > 66)), ("Antarctic ice", ic & (la < -55))):
        m = 86400 * 30 / 1000; W = c["flux"]; T = c["tflux"]
        print(f"{sea} {nm} 8 days from {date}: ice's water {aw(W.mean(0)[0], k) * m:+.3f} m a month (CICE {aw(T.mean(0)[0], k) * m:+.3f}); by day " + " ".join(f"{aw(W[D, 0], k) * m:+.2f}/{aw(T[D, 0], k) * m:+.2f}" for D in range(8)))
        t0, t8 = c["tx"][0], c["tx"][-1]; x8 = {n: r[n]["x"][-1] for n in r}
        print(f"   SSS change: model {aw(x8['ctl'][3] - t0[3], k):+.3f}, ACCESS {aw(t8[3] - t0[3], k):+.3f}, model without the ice's water and salt {aw(x8['nowater'][3] - t0[3], k):+.3f}, twice {aw(x8['double'][3] - t0[3], k):+.3f}; SST change: model {aw(x8['ctl'][2] - t0[2], k):+.3f}, ACCESS {aw(t8[2] - t0[2], k):+.3f}, without the ice's heat uptake {aw(x8['noheat'][2] - t0[2], k):+.3f}")
        q = k & (W.mean(0)[0].abs() > W.mean(0)[0][k].abs().median()); dS = x8["ctl"][3] - x8["nowater"][3]; w8 = W.sum(0)[0] * 86400
        dA = t8[3] - t0[3]; print(f"   where the ice's water is largest: effect of it on SSS {aw(dS, q):+.3f} psu for {aw(w8, q) / 1000:+.3f} m of water = mixed over {aw(-(33 * w8 / 1000) / torch.where(dS.abs() > 1e-3, dS, torch.full_like(dS, float('nan'))), q & (dS.abs() > 1e-3)):.0f} m; map correlation of SSS change with the water: model {cor((x8['ctl'][3] - t0[3])[k], W.mean(0)[0][k]):+.2f}, ACCESS {cor(dA[k], T.mean(0)[0][k]):+.2f}")
        u = k & ok; du = x8["ctl"][4:6] - x8["nowater"][4:6]; st = geo(-7.8e-4 * dS * 20.0); print(f"   currents: the ice's water changes them by {float(du[:, u].pow(2).sum(0).mean().sqrt()) * 100:.2f} cm/s rms (currents themselves {float(x8['ctl'][4:6][:, u].pow(2).sum(0).mean().sqrt()) * 100:.1f}); the density change over 20 m would give {float(st[:, u].pow(2).sum(0).mean().sqrt()) * 100:.2f} geostrophically; correlation u {cor(du[0][u], st[0][u]):+.2f}, v {cor(du[1][u], st[1][u]):+.2f}")
    for nm, k in (("Arctic ice", ic & (la > 66)), ("Antarctic ice", ic & (la < -55)), ("open mid-latitudes 30-55", (la.abs() > 30) & (la.abs() < 55))):
        u = k & ok & (H > 200); o = []
        for who, V, E, TA in (("ACCESS", c["tx"][-1][4:6], c["te"][-1], c["ttau"]), ("model", c["x"][-1][4:6], c["eta"][-1], c["tau"][-1])):
            ug = geo(E); z = lambda a: torch.complex(a[0][u], a[1][u]); ua = z(V - ug); ek = z(TA) / 1035 / f.view(-1)[tm][u].abs() / torch.exp(1j * 0 * ua.real); b = (ek.conj() * ua).mean() / (ek.abs() ** 2).mean(); rr = float((ek.conj() * ua).mean().abs() / (ek.abs().pow(2).mean() * ua.abs().pow(2).mean()).sqrt())
            o.append(f"{who}: geostrophic {float(ug[:, u].pow(2).sum(0).mean().sqrt()) * 100:.1f}, rest {float(ua.abs().pow(2).mean().sqrt()) * 100:.1f} cm/s, rest follows the stress r {rr:.2f} turned {float(torch.rad2deg(torch.angle(b))):+.0f} deg over {1 / float(b.abs()):.0f} m, flow vs geostrophic r {cor(V[0][u], ug[0][u]):.2f}/{cor(V[1][u], ug[1][u]):.2f}")
        print(f"FLOW {date} {nm}: " + " | ".join(o))
