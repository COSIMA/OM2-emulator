"""stress_test4.py's comparison: which u-corner does MOM's tau (j, i) sit on, and which MOM step gets CICE's step k?"""
exec(open("stress_test4.py").read().split("base = bulk(")[0])
tx, ty = bulk(*winds["float32 remap"], *currents["u_to_t"])
def t_to_u_off(x, dj, di):     # u (j, i) = mean of t (j+dj .. j+dj+1, i+di .. i+di+1)
    s = lambda a, n: np.roll(a, -n, -1)
    sh = lambda a, n: (np.concatenate([a[..., n:, :], np.full_like(a[..., :n, :], np.nan)], -2) if n > 0 else
                       (np.concatenate([np.full_like(a[..., :(-n), :], np.nan), a[..., :n, :]], -2) if n < 0 else a))
    c = np.stack([sh(s(x, di), dj), sh(s(x, di + 1), dj), sh(s(x, di), dj + 1), sh(s(x, di + 1), dj + 1)])
    return np.where(np.isfinite(c).all(0), np.nan_to_num(c).mean(0), np.nan)
with nc.Dataset(f"{R}/rerun_step/output000/ocean/ocean_step_flux__1970_01.nc") as ds:
    ds.set_auto_mask(False)
    momk = {lag: {k: np.where(np.abs(ds[k][K[0] + lag:K[-1] + lag + 1]) > 1e19, np.nan, ds[k][K[0] + lag:K[-1] + lag + 1]).astype(np.float64)
                  for k in ("tau_x", "tau_y")} for lag in (0, 1, 2)}
for lag in (0, 1, 2):
    for dj, di in ((0, 0), (-1, 0), (0, -1), (-1, -1)):
        out = []
        for k, p in (("tau_x", tx), ("tau_y", ty)):
            pu, m = t_to_u_off(p, dj, di)[:, sel], momk[lag][k][:, sel]
            ok = np.isfinite(pu) & np.isfinite(m)
            out.append(f"{k} {np.sqrt(((m - pu)[ok] ** 2).mean() / (m[ok] ** 2).mean()):.2%}")
        print(f"MOM step k+{lag}, corner offset ({dj:+d},{di:+d}): " + ", ".join(out), flush=True)
