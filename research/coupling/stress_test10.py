"""stress_test9: odd CICE steps are off. Try winds (and tas, huss, psl) of record (k + 1) // 2 on odd steps."""
src = open("stress_test4.py").read().split("base = bulk(")[0]
src = src.replace("rec = atm[torch.as_tensor(K) // 2]", "rec = atm[torch.as_tensor(K + 1) // 2]")
src = src.replace("x = np.asarray(d[v][np.unique(K // 2)], np.float64).reshape(len(np.unique(K // 2)), -1)",
                  "x = np.asarray(d[v][np.unique((K + 1) // 2)], np.float64).reshape(len(np.unique((K + 1) // 2)), -1)")
src = src.replace("raw[v] = y[np.searchsorted(np.unique(K // 2), K // 2)]", "raw[v] = y[np.searchsorted(np.unique((K + 1) // 2), (K + 1) // 2)]")
exec(src)
tx, ty = bulk(*winds["float32 remap"], uo_u, vo_u)
for k, p in (("tau_x", tx), ("tau_y", ty)):
    d = (mom[k] - p)[:, sel]; m = mom[k][:, sel]; ok = np.isfinite(d)
    num = np.where(ok, d ** 2, 0).sum(1); den = np.where(ok, m ** 2, 0).sum(1)
    for par in (0, 1):
        s = (K % 2) == par
        print(f"record (k+1)//2: {k} steps k % 2 == {par}: {np.sqrt(num[s].sum() / den[s].sum()):.3%}, worst step {np.sqrt(num[s] / den[s]).max():.3%}", flush=True)
