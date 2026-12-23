"""CICE_RunMod.F90: t2ugrid_vector(iostrsu) only when from_atm is called (every 2nd step). CICE's to_ugrid:
u(j,i) = 0.25 sum_4 x tarea / uarea, land (x = 0) included. Odd steps with that, even steps same index."""
exec(open("stress_test4.py").read().split("base = bulk(")[0])
tx, ty = bulk(*winds["float32 remap"], uo_u, vo_u)
def to_ugrid(x):
    x0 = np.nan_to_num(x) * ta
    north = lambda a: np.concatenate([a[..., 1:, :], a[..., -1:, :]], -2)
    e = lambda a: np.roll(a, -1, -1)
    return 0.25 * (x0 + e(x0) + north(x0) + north(e(x0))) / uarea
odd = (K % 2) == 1
for name, op in (("same index", lambda p: p), ("CICE to_ugrid", to_ugrid)):
    for k, p in (("tau_x", tx), ("tau_y", ty)):
        q = op(p)
        for par, sub in (("even", ~odd), ("odd", odd)):
            d = (mom[k] - q)[sub][:, sel]; m = mom[k][sub][:, sel]; ok = np.isfinite(d)
            print(f"{name:14s} {k} {par}: {np.sqrt((d[ok] ** 2).sum() / (m[ok] ** 2).sum()):.3%}, max abs {np.abs(d[ok]).max():.2e}", flush=True)
