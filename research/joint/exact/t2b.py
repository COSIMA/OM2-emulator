exec(open("t2.py").read().split("for name, a in")[0])
dat = np.nan_to_num(g("daidtt_1")) / 100 / 16          # %/day -> fraction per step
dad = np.nan_to_num(g("daidtd_1")) / 100 / 16
sp = np.sqrt((uocn - uvel) ** 2 + (vocn - vvel) ** 2)
for name, a in (("prev", aprev), ("prev + thermo", aprev + dat), ("now - dyn", aice - dad)):
    aiu = to_u(a); m = 1026 * 0.00536 * sp * (uocn - uvel) * aiu
    for lab, sel in (("all", aiu > 0.05), ("0.05-0.5", (aiu > 0.05) & (aiu < 0.5)), ("0.5-0.95", (aiu > 0.5) & (aiu < 0.95))):
        ok = sel & np.isfinite(sx) & np.isfinite(m); e = (sx - m)[ok]
        print(f"{name:14s} {lab:9s} rel rms {np.sqrt((e**2).mean() / (sx[ok]**2).mean()):.3g}")
