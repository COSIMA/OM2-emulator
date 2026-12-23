"""The whole merged stress, CICE's way, against MOM's raw tau at every ocean u-cell, January 1970 (MOM step k+1 vs
CICE step k):
  T = (1 - aice) bulk  -  aice strocnT,   strocnT = to_tgrid(strocn / aiu)  (CICE ice_dyn: per ice area, u -> t)
  sent: to_ugrid(T) on odd k (the steps CICE received the atmosphere), T at the same index on even k
by region; winds as the cache (no rotation) or rotated by ANGLET (cice coupling_nml rotate_winds = .true.)."""
exec(open("stress_test4.py").read().split("base = bulk(")[0])
north = lambda a: np.concatenate([a[..., 1:, :], a[..., -1:, :]], -2)
south = lambda a: np.concatenate([a[..., :1, :], a[..., :-1, :]], -2)
e = lambda a: np.roll(a, -1, -1); w_ = lambda a: np.roll(a, 1, -1)
def to_ugrid(x):
    x0 = np.nan_to_num(x) * ta
    return 0.25 * (x0 + e(x0) + north(x0) + north(e(x0))) / uarea
def to_tgrid(x):
    x0 = np.nan_to_num(x) * uarea
    return 0.25 * (x0 + w_(x0) + south(x0) + south(w_(x0))) / ta
aiu = to_ugrid(aice)
sx, sy = np.nan_to_num(gk("strocnx_1")), np.nan_to_num(gk("strocny_1"))
with np.errstate(invalid="ignore", divide="ignore"):
    sxT = to_tgrid(np.where(aiu > 0, sx / aiu, 0.0)); syT = to_tgrid(np.where(aiu > 0, sy / aiu, 0.0))
ang = np.asarray(f["ANGLET"][:], float)
odd = (K % 2) == 1
ulat = t_to_u(tlat[None])[0]
regions = {"all": np.isfinite(ulat), "|lat|<20": np.abs(ulat) < 20, "N of 65": ulat > 65, "S of -55": ulat < -55}
for rot in (False, True):
    u, v = winds["float32 remap"]
    if rot:
        u, v = u * np.cos(ang) + v * np.sin(ang), v * np.cos(ang) - u * np.sin(ang)
    bx, by = bulk(u, v, uo_u, vo_u)
    for k, b, s in (("tau_x", bx, sxT), ("tau_y", by, syT)):
        T = (1 - aice) * np.nan_to_num(b) - aice * s
        sent = np.where(odd[:, None, None], to_ugrid(T), T)
        d = mom[k] - sent
        out = []
        for name, sel_ in regions.items():
            m_, d_ = mom[k][:, sel_], d[:, sel_]
            ok = np.isfinite(m_) & np.isfinite(d_)
            out.append(f"{name} {np.sqrt((d_[ok] ** 2).sum() / (m_[ok] ** 2).sum()):.3%}")
        print(f"rotated={rot!s:5s} {k}: " + ", ".join(out), flush=True)
