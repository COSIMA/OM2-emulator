exec(open("t2.py").read().split("for name, a in")[0])
aiu = to_u(aprev); sp = np.sqrt((uocn - uvel) ** 2 + (vocn - vvel) ** 2)
m = 1026 * 0.00536 * sp * (uocn - uvel) * aiu
ok = (aiu > 0.05) & (aiu < 0.5) & np.isfinite(sx) & np.isfinite(m)
e = (sx - m); rel = np.abs(e[ok]) / (np.abs(sx[ok]) + 1e-6)
print("fraction exact (<1e-4 rel):", (rel < 1e-4).mean(), " median rel", np.median(rel))
bad = ok & (np.abs(e) > 1e-3 * np.abs(sx) + 1e-7)
print("bad points:", bad.sum(), "of", ok.sum(), "; uvel==0 there:", (uvel[bad] == 0).mean(), "; sx==0:", (sx[bad] == 0).mean())
print("ratio sx/m at bad (pct 10/50/90):", np.percentile((sx / np.where(m == 0, np.nan, m))[bad & (m != 0)], [10, 50, 90]))
# min mass masking? ice mass at U
hi = np.nan_to_num(g("hi_1")); print("hi at bad (pct 10/50/90):", np.percentile(to_u(hi)[bad], [10, 50, 90]), " at good:", np.percentile(to_u(hi)[ok & ~bad], [10, 50, 90]))
jj, ii = np.nonzero(bad.any(0))
print("bad rows:", np.unique(jj)[:20], "... n rows", len(np.unique(jj)), " cols sample", np.unique(ii)[:10])
