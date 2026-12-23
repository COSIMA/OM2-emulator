"""The top u-row (H-1, at the tripole fold): MOM's raw tau_x, tau_y there vs the merged CICE stress sent, with
three treatments of to_ugrid's northern neighbours at row H-1 (odd k; even k send T at the same index):
  replicate  the row itself (CICE halo as replicated: what stress_test14 and fast.ice_ocean_stress assume)
  fold       T(H-1, W-1-i), T(H-1, W-2-i) with the vector sign flipped (the tripole's north neighbours)
  fold_nosign  the same without the flip
plus the old emulator operator's (stress_grid.cice_ops) omission: row H-1 absent. January 1970 (2026-12-16)."""
exec(open("stress_test14.py").read().split("aiu = to_ugrid(aice)")[0])
import sys
def to_ugrid_v(x, mode, sign):
    x0 = np.nan_to_num(x) * ta
    if mode == "replicate":
        n = np.concatenate([x0[..., 1:, :], x0[..., -1:, :]], -2)
    else:
        fold = x0[..., -1:, ::-1] * (sign if mode == "fold" else 1.0)      # T(H-1, W-1-i)
        n = np.concatenate([x0[..., 1:, :], fold], -2)
    return 0.25 * (x0 + e(x0) + n + e(n)) / uarea
aiu = to_ugrid(aice)
sx, sy = np.nan_to_num(gk("strocnx_1")), np.nan_to_num(gk("strocny_1"))
with np.errstate(invalid="ignore", divide="ignore"):
    sxT = to_tgrid(np.where(aiu > 0, sx / aiu, 0.0)); syT = to_tgrid(np.where(aiu > 0, sy / aiu, 0.0))
odd = (K % 2) == 1
u, v = winds["float32 remap"]
bx, by = bulk(u, v, uo_u, vo_u)
for mode in ("replicate", "fold", "fold_nosign"):
    out = []
    for k, b, s in (("tau_x", bx, sxT), ("tau_y", by, syT)):
        T = (1 - aice) * np.nan_to_num(b) - aice * s
        sent = np.where(odd[:, None, None], to_ugrid_v(T, mode, -1.0), T)
        for name, rows in (("top row", slice(H - 1, H)), ("row H-2", slice(H - 2, H - 1)), ("all", slice(0, H))):
            m_, d_ = mom[k][:, rows], (mom[k] - sent)[:, rows]
            ok = np.isfinite(m_) & np.isfinite(d_)
            for parity, sel_t in (("odd", odd), ("even", ~odd)):
                mm, dd = m_[sel_t], d_[sel_t]; o = ok[sel_t]
                out.append(f"{k} {name} {parity} {np.sqrt((dd[o] ** 2).sum() / max((mm[o] ** 2).sum(), 1e-30)):.3%} (n {o.sum()})")
    print(mode + ":\n  " + "\n  ".join(out), flush=True)
