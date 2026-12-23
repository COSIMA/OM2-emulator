"""Odd CICE steps: (a) does MOM's tau just repeat the previous step's? (b) winds interpolated linearly in time
(half-way between records k // 2 and k // 2 + 1) on odd steps? (c) the previous step's ocean state?"""
exec(open("stress_test4.py").read().split("base = bulk(")[0])
odd = (K % 2) == 1
def score(name, px, py, sub=odd):
    out = []
    for k, p in (("tau_x", px), ("tau_y", py)):
        d = (mom[k] - p)[:, sel][sub]; m = mom[k][:, sel][sub]; ok = np.isfinite(d)
        out.append(f"{k} {np.sqrt((d[ok] ** 2).sum() / (m[ok] ** 2).sum()):.3%}")
    print(f"odd steps, {name:40s} " + ", ".join(out), flush=True)
prev = {k: np.concatenate([mom[k][:1] * np.nan, mom[k][:-1]]) for k in mom}
score("MOM's own previous step", prev["tau_x"], prev["tau_y"])
recs = np.unique(np.concatenate([K // 2, K // 2 + 1]))
r2 = {}
for v in ("uas", "vas"):
    with nc.Dataset(f"{R}/data/jra_flux/{v}_input4MIPs_atmosphericState_OMIP_MRI-JRA55-do-1-4-0_gr_197001010000-197012312100.nc") as d:
        x = np.asarray(d[v][recs], np.float64).reshape(len(recs), -1)
    y = (M @ x.T).T.reshape(len(recs), H, W)
    r2[v] = 0.5 * (y[np.searchsorted(recs, K // 2)] + y[np.searchsorted(recs, K // 2 + 1)])
score("winds mid-way between records", *bulk(r2["uas"], r2["vas"], uo_u, vo_u))
sst_prev = np.concatenate([sst[:1], sst[:-1]]); uo_prev = np.concatenate([uo_u[:1], uo_u[:-1]]); vo_prev = np.concatenate([vo_u[:1], vo_u[:-1]])
sst_save = sst
sst = sst_prev
score("previous step's sst and currents", *bulk(*winds["float32 remap"], uo_prev, vo_prev))
sst = sst_save
score("baseline", *bulk(*winds["float32 remap"], uo_u, vo_u))
