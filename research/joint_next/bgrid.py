"""MOM5's B-grid structure for the emulator's tracer-cell surface velocities.

MOM keeps velocity at the cell corners (U-points); a corner is wet where MOM writes a velocity (usurf finite), land
corners are 0. The ingest (native.u_to_t) gives each tracer cell the mean of its wet corners among u(j, i), u(j, i-1),
u(j-1, i), u(j-1, i-1) (none: 0), i.e. T = M U with M (N_T, N_U) that mean. A one-corner cell has no velocity of its own:
its corner is shared with the three other ocean cells around it. The emulator predicts T freely, so project() maps it
onto the range of M: the corner velocities that fit it best (least squares, CGLS from 0, ITERS iterations), mapped back.
ACCESS-OM2's own velocities are in that range by construction (check_bgrid: P(T) = T); what is removed is what MOM
cannot have (a one-corner cell's own velocity, any velocity at a cell with no wet corner).
"""
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/scratch/pawsey0364/txs156/OM2-emulator")
SNAP = ROOT / "rerun" / "1970" / "ocean" / "ocean_step_snap__1970_01.nc"
CACHE = ROOT / "native" / "bgrid.pt"
ITERS = 30


def build(ocean_cells, shape):
    """-> dict: t_idx (N_T, 4) corner indices into the wet corners, t_w (N_T, 4) weights (1/count, 0 padding);
    u_idx (N_U, 4) the tracer cells (ocean index) each wet corner is a corner of, u_w (N_U, 4) their weights (M^T)"""
    if CACHE.exists():
        return torch.load(CACHE, weights_only=False)
    import netCDF4
    with netCDF4.Dataset(SNAP) as d:
        d.set_auto_mask(False)
        var = d["usurf"]
        x = np.asarray(var[0], dtype=np.float32)
        fill = getattr(var, "_FillValue", getattr(var, "missing_value", None))
        wet_u = np.isfinite(x) & (np.abs(x) < 1e19) & ((x != np.float32(fill)) if fill is not None else True)
    H, W = shape
    assert wet_u.shape == (H, W)
    u_number = -np.ones(H * W, np.int64)
    u_number[np.flatnonzero(wet_u)] = np.arange(int(wet_u.sum()))
    oc = np.asarray(ocean_cells)
    j, i = np.divmod(oc, W)
    corners = []
    for dj, di in ((0, 0), (0, -1), (-1, 0), (-1, -1)):
        jj, ii = j + dj, (i + di) % W
        n = np.where(jj >= 0, u_number[np.clip(jj, 0, H - 1) * W + ii], -1)
        corners.append(n)
    corners = np.stack(corners, 1)                                              # (N_T, 4), -1: dry
    count = (corners >= 0).sum(1)
    t_w = np.where(corners >= 0, 1.0 / np.maximum(count, 1)[:, None], 0.0)
    t_idx = np.where(corners >= 0, corners, 0)
    # M^T: for each wet corner, the tracer cells it is a corner of
    N_U = int(wet_u.sum())
    rows, cols = np.nonzero(corners >= 0)
    u_of = corners[rows, cols]
    order = np.argsort(u_of, kind="stable")
    u_sorted, t_sorted, w_sorted = u_of[order], rows[order], t_w[rows, cols][order]
    start = np.searchsorted(u_sorted, np.arange(N_U))
    pos = np.arange(len(u_sorted)) - start[u_sorted]
    K = int(pos.max()) + 1
    u_idx, u_w = np.zeros((N_U, K), np.int64), np.zeros((N_U, K))
    u_idx[u_sorted, pos], u_w[u_sorted, pos] = t_sorted, w_sorted
    out = {"t_idx": torch.from_numpy(t_idx), "t_w": torch.from_numpy(t_w), "u_idx": torch.from_numpy(u_idx),
           "u_w": torch.from_numpy(u_w), "count": torch.from_numpy(count)}
    torch.save(out, CACHE)
    return out


def project(T, op, iters=ITERS):
    """T (..., N_T) tracer-cell velocities (physical) -> M U*, U* = argmin |M U - T| (CGLS from 0), same shape"""
    t_idx, t_w, u_idx, u_w = op
    M = lambda U: (U[..., t_idx] * t_w).sum(-1)                  # (..., N_U) -> (..., N_T)
    Mt = lambda r: (r[..., u_idx] * u_w).sum(-1)                 # (..., N_T) -> (..., N_U)
    r = T
    s = Mt(r)
    p, gamma = s, (s * s).sum(-1, keepdim=True)
    U = torch.zeros_like(s)
    for _ in range(iters):
        q = M(p)
        alpha = gamma / (q * q).sum(-1, keepdim=True).clamp(min=1e-30)
        U = U + alpha * p
        r = r - alpha * q
        s = Mt(r)
        g2 = (s * s).sum(-1, keepdim=True)
        p = s + g2 / gamma.clamp(min=1e-30) * p
        gamma = g2
    return T - r
