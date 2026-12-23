"""Where does the 16% stress residual of merge.py come from? MOM's tau (u_to_t'd, as the native ingest) against:
  T     the merge on t-cells (merge.py)
  TUT   the same merge put through t->u (the 4 t-cells around each u-corner, as MOM would to get its u-cell stress)
        and back through u_to_t (as our ingest of MOM's tau)
split by open water (aice < 1e-3: the bulk formula alone) and ice (aice > 0.5), January 1970 days 10-25."""
import sys
import numpy as np, netCDF4 as nc, torch
exec(open("merge.py").read().split("a = ice[\"area\"].double()")[0])
from ingest import u_to_t
H, W = 300, 360
def grid(x):
    g = np.full((x.shape[0], H * W), np.nan); g[:, cells] = x.numpy(); return g.reshape(-1, H, W)
def t_to_u(g):              # u-corner (j, i) is NE of t (j, i): mean of t (j,i), (j,i+1), (j+1,i), (j+1,i+1) that are ocean
    north = lambda x: np.concatenate([x[:, 1:], np.full_like(x[:, :1], np.nan)], 1)
    c = np.stack([g, np.roll(g, -1, -1), north(g), north(np.roll(g, -1, -1))])
    n = np.isfinite(c).sum(0)
    with np.errstate(invalid="ignore"):
        return np.where(n == 4, np.nansum(c, 0) / 4, np.nan)          # MOM: a u-cell is ocean only if all 4 t-cells are
smooth = lambda x: torch.from_numpy(np.nan_to_num(u_to_t(t_to_u(grid(x))).reshape(len(K), -1)[:, cells]))
a = ice["area"].double()
for k in ("taux", "tauy"):
    variants = {"T": parts[k], "TUT": smooth(parts[k])}
    for reg, sel in (("open water", (aice < 1e-3).all(0)), ("ice > 0.5", (aice > 0.5).all(0)), ("all", torch.ones_like(lat, dtype=bool))):
        m = mom[k][:, sel]
        rms = lambda x: (x.pow(2) * a[sel]).sum(1).div(a[sel].sum()).mean().sqrt().item()
        print(f"{k} {reg:11s} rms MOM {rms(m):.4g}: " + ", ".join(f"{v} resid {rms(m - p[:, sel]) / rms(m):.1%}" for v, p in variants.items()), flush=True)
