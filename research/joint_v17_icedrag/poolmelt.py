"""do the pool's own summers melt? the ice's water over the Arctic (>70N) in the pool's states dated 25 June - 15 July, by age"""
import os, re, datetime as D, numpy as np, torch, netCDF4
R = "/scratch/pawsey0364/txs156/OM2-emulator/"; P = R + "native/joint_v12_pool/pool/"; g = netCDF4.Dataset(R + "rerun_step/output000/ocean/ocean_grid.nc"); tm = np.flatnonzero(np.load("vbound/tmask.npy").ravel())
la, A = (np.ma.filled(g[k][:], 0).squeeze().ravel()[tm] for k in ("geolat_t", "area_t")); k = torch.from_numpy(la > 70); A = torch.from_numpy(A.astype(np.float64)); w = (A * k) / A[k].sum(); r = []
for f in os.listdir(P):
    m = re.match(r"d(\d+)_a(\d+)_e(\d+)", f)
    if not m: continue
    d, a, e = map(int, m.groups()); t = D.date(1970, 1, 1) + D.timedelta(d)
    if not (D.date(t.year, 6, 25) <= t <= D.date(t.year, 7, 15)): continue
    try: s = torch.load(P + f, map_location="cpu", weights_only=False)
    except Exception: continue
    r.append((a, e, float((s["parts"][0, 0].double() * w).sum()) * 2592, float((s["ice_cur"][0, :5].sum(0).double() * w).sum())))
r = np.array(r); print("POOLMELT states", len(r))
for lo, hi in ((0, 20), (20, 40), (40, 60), (60, 90), (90, 400)):
    for e0, e1 in ((0, 14), (15, 22)):
        q = r[(r[:, 0] > lo) & (r[:, 0] <= hi) & (r[:, 1] >= e0) & (r[:, 1] <= e1)]
        if len(q): print(f"POOLMELT age {lo}-{hi} epochs {e0}-{e1}: {len(q)} states, ice's water {q[:, 2].mean():+.2f} m a month (min {q[:, 2].min():+.2f}, max {q[:, 2].max():+.2f}), ice area {q[:, 3].mean():.2f}, not melting (<0.15) {(q[:, 2] < .15).mean() * 100:.0f}%")
