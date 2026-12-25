import os, re, datetime as D, numpy as np, torch, netCDF4
R = "/scratch/pawsey0364/txs156/OM2-emulator/"; P = R + "native/joint_v14_long/pool/"; g = netCDF4.Dataset(R + "rerun_step/output000/ocean/ocean_grid.nc"); tm = np.flatnonzero(np.load("vbound/tmask.npy").ravel())
la, A = (torch.from_numpy(np.ma.filled(g[k][:], 0).squeeze().ravel()[tm].astype(np.float64)) for k in ("geolat_t", "area_t")); o = []
for f in os.listdir(P):
    m = re.match(r"d(\d+)_a(\d+)_e14_1\.pt$", f)
    if m and int(m[2]) <= 450 and int(m[2]) % 10 == 0:
        x = torch.load(P + f, map_location="cpu", weights_only=False)["ice_cur"][0].double(); v = []
        for k in (la > 70, la < -62): w = A * k * (x[:5].sum(0) > .15); v.append(float((x[15] * w).sum() / w.sum()))
        o.append((int(m[2]), str(D.date(1970, 1, 1) + D.timedelta(int(m[1]))), *v))
for a, d, n, s in sorted(o): print(f"TSFC day {a} {d}: ice surface Arctic {n:.1f} C, Antarctic {s:.1f} C")
