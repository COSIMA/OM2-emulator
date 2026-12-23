exec(open("closures.py").read().split("# T1")[0])
uarea_ = uarea
def to_u(a):
    a = np.nan_to_num(a) * tarea
    e = np.roll(a, -1, -1); n = np.concatenate([a[..., 1:, :], a[..., -1:, :] * 0], -2); ne = np.roll(n, -1, -1)
    return 0.25 * (a + e + n + ne) / uarea_
aprev = np.nan_to_num(np.asarray(d["aice_1"][K0 - 1:K1 - 1]).astype(float)); aprev[np.abs(aprev) > 1e19] = 0
uprev, vprev = (np.asarray(d[k][K0 - 1:K1 - 1]).astype(float) for k in ("uvel_1", "vvel_1"))
for name, a in (("aice now", aice), ("aice prev", aprev)):
    aiu = to_u(a)
    for vname, (u0, v0) in (("uvel now", (uvel, vvel)), ("uvel prev in |du|", (uprev, vprev))):
        sp = np.sqrt((uocn - u0) ** 2 + (vocn - v0) ** 2)
        m = 1026 * 0.00536 * sp * (uocn - uvel) * aiu
        for lab, sel in (("all aiu>0.05", aiu > 0.05), ("aiu>0.95", aiu > 0.95), ("0.05<aiu<0.5", (aiu > 0.05) & (aiu < 0.5))):
            ok = sel & np.isfinite(sx) & np.isfinite(m)
            e = (sx - m)[ok]
            print(f"{name:9s} {vname:18s} {lab:14s} rel rms {np.sqrt((e**2).mean() / (sx[ok]**2).mean()):.3g}  n {ok.sum()}")
