"""Even steps (CICE sends T at the same index): what MOM holds at u-row H-1. The tripole fold makes a u-vector there
antisymmetric, u(H-1, i) = -u(H-1, W-2-i) (CICE's fold to_ugrid gives exactly that on odd steps: stress_test15);
test how MOM imposes it on a same-index row. 2026-12-16."""
exec(open("stress_test15.py").read().split("for mode in (")[0])
ev = ~odd
i = np.arange(W); j = (W - 2 - i) % W
def variants(x):
    r = x[:, -1]
    yield "same index", r
    yield "antisym mean", 0.5 * (r - r[:, j])
    left = i <= (W - 2) // 2
    yield "keep west half", np.where(left, r, -r[:, j])
    yield "keep east half", np.where(left, -r[:, j], r)
    yield "keep west (i<W/2)", np.where(i < W // 2, r, -r[:, j])
    yield "keep east (i>=W/2-1)", np.where(i >= W // 2 - 1, r, -r[:, j])
for k, b, s in (("tau_x", bx, sxT), ("tau_y", by, syT)):
    T = ((1 - aice) * np.nan_to_num(b) - aice * s)[ev]
    m_ = mom[k][ev][:, -1]
    for name, p in variants(T):
        ok = np.isfinite(m_) & np.isfinite(p)
        print(f"{k} even {name:22s} {np.sqrt(((m_ - p)[ok] ** 2).sum() / (m_[ok] ** 2).sum()):.3%}", flush=True)
    # where does the same-index error sit?
    d = np.abs(m_ - T[:, -1]); ok = np.isfinite(d)
    col = np.nanmean(np.where(ok, d, np.nan), 0)
    print(f"{k} same-index error by column: worst columns {np.argsort(-np.nan_to_num(col))[:8].tolist()}", flush=True)
