"""Odd CICE steps: least-squares MOM tau = a p(record k//2) + b p(record k//2 + 1), tropics ice-free."""
exec(open("stress_test4.py").read().split("base = bulk(")[0])
odd = (K % 2) == 1
recs = np.unique(np.concatenate([K // 2, K // 2 + 1]))
Y = {}
for v in ("uas", "vas"):
    with nc.Dataset(f"{R}/data/jra_flux/{v}_input4MIPs_atmosphericState_OMIP_MRI-JRA55-do-1-4-0_gr_197001010000-197012312100.nc") as d:
        x = np.asarray(d[v][recs], np.float64).reshape(len(recs), -1)
    Y[v] = (M @ x.T).T.reshape(len(recs), H, W)
w0 = [Y[v][np.searchsorted(recs, K // 2)] for v in ("uas", "vas")]
w1 = [Y[v][np.searchsorted(recs, K // 2 + 1)] for v in ("uas", "vas")]
p0, p1 = bulk(*w0, uo_u, vo_u), bulk(*w1, uo_u, vo_u)
for c, k in ((0, "tau_x"), (1, "tau_y")):
    m = mom[k][odd][:, sel]; a0 = p0[c][odd][:, sel]; a1 = p1[c][odd][:, sel]
    ok = np.isfinite(m) & np.isfinite(a0) & np.isfinite(a1)
    A = np.stack([a0[ok], a1[ok]], 1); coef, *_ = np.linalg.lstsq(A, m[ok], rcond=None)
    res = m[ok] - A @ coef
    print(f"{k}: a {coef[0]:.4f}, b {coef[1]:.4f}, resid {np.sqrt((res ** 2).sum() / (m[ok] ** 2).sum()):.3%}", flush=True)
# winds blended in time before the bulk, weight w on the next record
for w in (0.25, 0.5 / 1.5, 0.5):
    pw = bulk(*[(1 - w) * a + w * b for a, b in zip(w0, w1)], uo_u, vo_u)
    out = []
    for c, k in ((0, "tau_x"), (1, "tau_y")):
        m = mom[k][odd][:, sel]; p = pw[c][odd][:, sel]; ok = np.isfinite(m) & np.isfinite(p)
        out.append(f"{k} {np.sqrt(((m - p)[ok] ** 2).sum() / (m[ok] ** 2).sum()):.3%}")
    print(f"winds (1-w) rec + w next, w={w:.3f}: " + ", ".join(out), flush=True)
