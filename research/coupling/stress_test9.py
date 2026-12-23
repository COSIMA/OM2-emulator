"""Where in time is stress_test8's residual? By CICE step parity (first/second half of a JRA record) and per step."""
exec(open("stress_test4.py").read().split("base = bulk(")[0])
tx, ty = bulk(*winds["float32 remap"], uo_u, vo_u)
r = {}
for k, p in (("tau_x", tx), ("tau_y", ty)):
    d = (mom[k] - p)[:, sel]; m = mom[k][:, sel]; ok = np.isfinite(d)
    num = np.where(ok, d ** 2, 0).sum(1); den = np.where(ok, m ** 2, 0).sum(1)
    r[k] = np.sqrt(num / den)
    for par in (0, 1):
        s = (K % 2) == par
        print(f"{k} steps with k % 2 == {par}: {np.sqrt(num[s].sum() / den[s].sum()):.2%}")
print("per step (k, tau_x, tau_y):")
for j in range(0, len(K), 4):
    print(" ".join(f"{K[i]}:{r['tau_x'][i]:.3f}/{r['tau_y'][i]:.3f}" for i in range(j, min(j + 4, len(K)))))
