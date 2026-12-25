"""
The stress MOM's data carries, from a stress on the t-cells: MOM puts the t-cell stress the coupler gives it onto its
u-cells (the mean of the four t-cells around each u-corner, a u-cell being ocean only where all four are), and our
ingests put MOM's u-cell tau_x, tau_y back onto the t-cells (native.u_to_t: the mean of the ocean u-corners around a
t-cell). The emulator's flux inputs are MOM's tau after that round trip, so the coupler's merged stress goes through it
too: research/coupling/stress_test.py, open water, January 1970: residual 15.4% -> 11.6% (tau_x), 17.2% -> 12.3% (tau_y).

`tut(cells, mask)` -> a sparse (N, N) matrix M at the ocean cells: stress_on_mom_grid = M @ stress (cells along dim 0).
Longitude periodic; the northern row has no u-corners to its north (the tripolar fold is not joined).
"""
import numpy as np
import torch


def tut(cells, mask):
    H, W = mask.shape
    ocean = mask.ravel().astype(bool)
    index = np.full(H * W, -1)
    index[cells] = np.arange(len(cells))
    j, i = np.meshgrid(np.arange(H - 1), np.arange(W), indexing="ij")          # u-corner (j, i): NE of t (j, i)
    corners = [(j, i), (j, (i + 1) % W), (j + 1, i), (j + 1, (i + 1) % W)]
    flat = [jj * W + ii for jj, ii in corners]
    valid = np.all([ocean[f] for f in flat], axis=0)                            # (H-1, W) u-cells that are ocean
    u_cells = np.flatnonzero(valid.ravel())                                     # u-corner ids (in the (H-1) x W grid)
    # T -> U: each valid u-corner, 1/4 of each of its 4 t-cells
    rows = np.repeat(np.arange(len(u_cells)), 4)
    cols = np.stack([index[f.ravel()[u_cells]] for f in flat], 1).ravel()
    t2u = torch.sparse_coo_tensor(np.stack([rows, cols]), np.full(len(rows), 0.25), (len(u_cells), len(cells)))
    # U -> T: each ocean t-cell, the mean of its valid u-corners: (j, i), (j, i-1), (j-1, i), (j-1, i-1)
    uid = np.full((H - 1) * W, -1)
    uid[u_cells] = np.arange(len(u_cells))
    tj, ti = np.divmod(cells, W)
    cand = []
    for dj, di in ((0, 0), (0, -1), (-1, 0), (-1, -1)):
        cj, ci = tj + dj, (ti + di) % W
        ok = (cj >= 0) & (cj < H - 1)
        u = np.where(ok, uid[np.clip(cj, 0, H - 2) * W + ci], -1)
        cand.append(u)
    cand = np.stack(cand, 1)                                                    # (N, 4) u ids or -1
    n = (cand >= 0).sum(1)
    r, k = np.nonzero(cand >= 0)
    u2t = torch.sparse_coo_tensor(np.stack([r, cand[r, k]]), 1.0 / n[r], (len(cells), len(u_cells)))
    return torch.sparse.mm(u2t.coalesce().double(), t2u.coalesce().double()).coalesce().float()


def apply(m, x):
    """x (..., N) -> M x along the last dimension"""
    shape = x.shape
    return torch.sparse.mm(m, x.reshape(-1, shape[-1]).T.float()).T.reshape(shape)


def cice_ops(cells, mask, tarea, uarea):
    """
    CICE -> MOM -> our ingest, for a t-cell stress T (research/coupling/stress_test13.py, 14.py: 0.18% of MOM's tau):
    CICE sends T as it is on the steps it did not receive the atmosphere, to_ugrid(T) on those it did
    (CICE_RunMod.F90: t2ugrid_vector only after from_atm); MOM takes either as already on its u-cells (ocean_sbc.F90:
    'assume the u_flux and v_flux from coupler are on B-grid', times umask); our ingests average MOM's u-cells back
    onto the t-cells (native.u_to_t).
    Returns (same_index, to_ugrid): sparse (N, N) M with  stress_in_our_data = M @ T  for MOM steps s whose CICE step
    s - 1 did not / did receive the atmosphere: global MOM step s odd / even.
    to_ugrid(T)(j, i) = 1/4 sum of T tarea over t (j..j+1, i..i+1) / uarea(j, i), land t-cells 0.
    """
    H, W = mask.shape
    ocean = mask.ravel().astype(bool)
    index = np.full(H * W, -1)
    index[cells] = np.arange(len(cells))
    j, i = np.meshgrid(np.arange(H - 1), np.arange(W), indexing="ij")
    corners = [(j, i), (j, (i + 1) % W), (j + 1, i), (j + 1, (i + 1) % W)]
    flat = [jj * W + ii for jj, ii in corners]
    valid = np.all([ocean[f] for f in flat], axis=0)
    u_cells = np.flatnonzero(valid.ravel())                                     # ids in the (H-1) x W u-grid
    ta, ua = np.asarray(tarea, float).ravel(), np.asarray(uarea, float)[:H - 1].ravel()
    # same index: u (j, i) <- t (j, i)
    same = torch.sparse_coo_tensor(np.stack([np.arange(len(u_cells)), index[u_cells]]), np.ones(len(u_cells)),
                                   (len(u_cells), len(cells)))
    rows = np.repeat(np.arange(len(u_cells)), 4)
    tids = np.stack([f.ravel()[u_cells] for f in flat], 1)                      # (U, 4) t ids (all ocean)
    w = 0.25 * ta[tids] / ua[u_cells][:, None]
    tou = torch.sparse_coo_tensor(np.stack([rows, index[tids].ravel()]), w.ravel(), (len(u_cells), len(cells)))
    uid = np.full((H - 1) * W, -1)
    uid[u_cells] = np.arange(len(u_cells))
    tj, ti = np.divmod(cells, W)
    cand = []
    for dj, di in ((0, 0), (0, -1), (-1, 0), (-1, -1)):
        cj, ci = tj + dj, (ti + di) % W
        ok = (cj >= 0) & (cj < H - 1)
        cand.append(np.where(ok, uid[np.clip(cj, 0, H - 2) * W + ci], -1))
    cand = np.stack(cand, 1)
    n = (cand >= 0).sum(1)
    r, k = np.nonzero(cand >= 0)
    u2t = torch.sparse_coo_tensor(np.stack([r, cand[r, k]]), 1.0 / n[r], (len(cells), len(u_cells))).coalesce().double()
    mm = lambda a: torch.sparse.mm(u2t, a.coalesce().double()).coalesce().float()
    return mm(same), mm(tou)


def cice_stress(ops, steps, x):
    """x (B, 2, N) t-cell stress -> what our data holds, for global MOM steps `steps` (B,): ops = cice_ops(...)"""
    even = (steps % 2 == 0)
    same, tou = apply(ops[0], x), apply(ops[1], x)
    return torch.where(even.view(-1, *([1] * (x.dim() - 1))), tou, same)
