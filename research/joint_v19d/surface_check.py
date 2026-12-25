"""surface.py against CICE itself: from CICE's state of the step before and the weather, the surface temperature and the melt at the top. argv: segment (year quarter)"""
import sys, glob, numpy as np, torch, netCDF4, surface
torch.set_num_threads(8); y, q = int(sys.argv[1]), int(sys.argv[2]); R = "/scratch/pawsey0364/txs156/OM2-emulator/"
f = [p for p in glob.glob(R + f"rerun_step/output{4 * (y - 1970) + q:03d}/ice/OUTPUT/iceh_inst.*.nc") if ".tmp" not in p][0]; ds = netCDF4.Dataset(f); tm = np.flatnonzero(np.load("vbound/tmask.npy").ravel())
g = netCDF4.Dataset(R + "rerun_step/output000/ocean/ocean_grid.nc"); la, A = (np.ma.filled(g[k][:], 0).squeeze().ravel()[tm].astype(float) for k in ("geolat_t", "area_t")); atm = torch.load(R + f"ice/atm_{y}.pt", mmap=True)["records"]
n = ds["aicen_1"].shape[0]; first = sum([90, 91, 92, 92][:q]) * 16 + (16 if q and y % 4 == 0 else 0); ang = np.zeros(1)
def rd(k, i): x = np.ma.filled(ds[k][i], np.nan).astype(np.float64); x[np.abs(x) > 1e19] = np.nan; return torch.from_numpy(np.nan_to_num(x.reshape(-1, 300 * 360)[:, tm] if x.ndim == 3 else x.reshape(-1)[tm]))
acc = {}
for i in range(5, n, 37):      # steps spread over the quarter and the hours of the day
    s = [rd(k, i - 1)[None] for k in ("aicen_1", "vicen_1", "vsnon_1", "Tsfc_1")]; a9 = atm[(first + i) // 2].double()[None]; a9[:, 2] = (a9[:, 2] ** 2 + a9[:, 3] ** 2).sqrt(); a9[:, 3] = 0
    ts, sn, ic = surface.budget(*s, a9, torch.zeros(1, 2, len(tm), dtype=torch.float64), rd("sss_1", i)[None], 5400.0)
    ar = s[0]; T = (ts * ar).sum(1)[0] / ar.sum(1)[0].clamp_min(1e-6); Tc = rd("Tsfc_1", i); c = 5400 * 0.01 / 86400; mt, ms = rd("meltt_1", i) * c, rd("melts_1", i) * c
    for nm, k in (("Arctic", la > 60), ("Antarctic", la < -55)):
        k = torch.from_numpy(k) & (ar.sum(1)[0] > .15); m = (first + i) // 16 // 30; w = torch.from_numpy(A)[k]
        if k.any(): acc.setdefault((nm, m), []).append(torch.stack([T[k], Tc[k], sn[0].sum(0)[k], ms[k], ic[0].sum(0)[k], mt[k], w]))
for (nm, m), v in sorted(acc.items()):
    v = torch.cat(v, 1); w = v[6] / v[6].sum(); M = lambda x: float((x * w).sum()); r = lambda a, b: float(torch.corrcoef(torch.stack([a, b]))[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan"); d = 16 * 30 * 100
    print(f"SURF {y} month {m + 1} {nm}: surface temperature {M(v[0]):.2f} CICE {M(v[1]):.2f} C, rms {M((v[0] - v[1]) ** 2) ** .5:.2f}, r {r(v[0], v[1]):.3f} | snow melt {M(v[2]) * d:.2f} / {M(v[3]) * d:.2f} cm a month r {r(v[2], v[3]):.2f} | ice top melt {M(v[4]) * d:.2f} / {M(v[5]) * d:.2f} r {r(v[4], v[5]):.2f}", flush=True)
