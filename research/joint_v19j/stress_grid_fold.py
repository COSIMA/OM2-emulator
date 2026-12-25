"""
stress_grid.cice_ops with MOM's top u-row (H-1, at the tripole fold) included (2026-12-16).

stress_grid.cice_ops builds u-cells for rows 0..H-2 only, so the emulator's t-cells of row H-1 took their stress from
the u-corners to their south alone, while our ingest (native.u_to_t) averages MOM's u-row H-1 in too: the difference
went into ACCESS-OM2's prescribed residual (rest_noice) over the central Arctic. Here every wet u-corner of MOM's
(native/ugrid/vel_1970.pt's umask: where MOM's usurf is defined) is a u-cell, and to_ugrid's northern neighbours of
row H-1 are the tripole's: T(H-1, W-1-i), T(H-1, W-2-i), the vector's sign flipped; and MOM keeps u-row H-1's
western half (i <= (W-2)/2) and sets its eastern half to the fold's mirror, u(H-1, i) = -u(H-1, W-2-i) (its tripole
halo update of a u-vector). Against MOM's raw tau at u-row H-1, January 1970 (research/coupling/stress_test15.py,
16.py): odd steps (to_ugrid) 7.7% -> 0.04% (tau_x), 7.5% -> 0.05% (tau_y) with the fold's neighbours (the row
replicated: 7.7%; unflipped: 100%); even steps (the same index) 14.2% -> 0.17% (tau_x), 14.7% -> 0.33% (tau_y) with
the eastern half mirrored.
The u -> t back-average is native.u_to_t's: each t-cell the mean of its wet corners (j, i), (j, i-1), (j-1, i),
(j-1, i-1), u-row H-1 included.

    same_index, to_ugrid = cice_ops_fold(cells, mask, tarea, uarea)      # as stress_grid.cice_ops
"""
import os
import numpy as np
import torch

NORTH_OF_TOP_ROW = "fold"
UMASK = os.path.join(os.environ.get("OM2_ROOT", "/scratch/pawsey0364/txs156/OM2-emulator"), "native/ugrid/vel_1970.pt")


def u_ops(cells, mask, tarea, uarea, north=None):
    """the CICE -> MOM operators onto MOM's wet u-corners: scipy (U, N) same_index, to_ugrid, and the corners' ids
    on the H x W grid (u_cells)"""
    north = north or NORTH_OF_TOP_ROW
    H, W = mask.shape
    index = np.full(H * W, -1)
    index[cells] = np.arange(len(cells))
    # MOM's wet u-corners: corner (j, i) (NE of t (j, i)) is stored at t-cell (j, i)'s index (ugrid/ingest_u.py)
    um = torch.load(UMASK, weights_only=False, mmap=True)["umask"].numpy().astype(bool)
    wet = np.zeros(H * W, bool)
    wet[cells[um]] = True
    u_cells = np.flatnonzero(wet)                                               # u-corner ids on the H x W grid
    uj, ui = np.divmod(u_cells, W)
    # the 4 t-cells of each corner: (j, i), (j, i+1), north (j+1, i), (j+1, i+1); at j = H-1 by NORTH_OF_TOP_ROW
    t_sw = uj * W + ui
    t_se = uj * W + (ui + 1) % W
    top = uj == H - 1
    nj = np.minimum(uj + 1, H - 1)
    if north == "fold":
        n_w = np.where(top, (H - 1) * W + (W - 1 - ui), nj * W + ui)
        n_e = np.where(top, (H - 1) * W + (W - 2 - ui) % W, nj * W + (ui + 1) % W)
        sign_n = np.where(top, -1.0, 1.0)
    else:
        n_w, n_e = nj * W + ui, nj * W + (ui + 1) % W
        sign_n = np.ones(len(u_cells))
    tids = np.stack([t_sw, t_se, n_w, n_e], 1)                                  # (U, 4) t ids
    sgn = np.stack([np.ones(len(u_cells)), np.ones(len(u_cells)), sign_n, sign_n], 1)
    assert (index[tids] >= 0).all(), "a wet u-corner with a land t-cell"
    ta, ua = np.asarray(tarea, float).ravel(), np.asarray(uarea, float).ravel()
    U = len(u_cells)
    import scipy.sparse as sp
    same = sp.csr_matrix((np.ones(U), (np.arange(U), index[t_sw])), shape=(U, len(cells)))
    rows = np.repeat(np.arange(U), 4)
    w = 0.25 * ta[tids] / ua[u_cells][:, None] * sgn
    tou = sp.csr_matrix((w.ravel(), (rows, index[tids].ravel())), shape=(U, len(cells)))
    # MOM's fold on u-row H-1: the eastern half is minus the mirror of the western (u(i) = -u(W-2-i))
    uid0 = np.full(H * W, -1); uid0[u_cells] = np.arange(U)
    east = np.flatnonzero(top & (ui > (W - 2) // 2))
    mirror = uid0[(H - 1) * W + (W - 2 - ui[east]) % W]
    keep = np.ones(U); keep[east] = 0.0
    def folded(m):
        m = sp.diags(keep) @ m
        if len(east):
            has = mirror >= 0
            P = sp.csr_matrix((-np.ones(has.sum()), (east[has], mirror[has])), shape=(U, U))
            m = m + P @ m              # east rows (zeroed above) <- minus their western mirror's
        return m
    return folded(same), folded(tou), u_cells


def cice_ops_fold(cells, mask, tarea, uarea, north=None):
    H, W = mask.shape
    same, tou, u_cells = u_ops(cells, mask, tarea, uarea, north)
    U = len(u_cells)
    def coo(m):
        m = m.tocoo()
        return torch.sparse_coo_tensor(np.stack([m.row, m.col]), m.data, m.shape)
    same, tou = coo(same), coo(tou)
    # u -> t: native.u_to_t
    uid = np.full(H * W, -1)
    uid[u_cells] = np.arange(U)
    tj, ti = np.divmod(cells, W)
    cand = []
    for dj, di in ((0, 0), (0, -1), (-1, 0), (-1, -1)):
        cj, ci = tj + dj, (ti + di) % W
        cand.append(np.where(cj >= 0, uid[np.clip(cj, 0, H - 1) * W + ci], -1))
    cand = np.stack(cand, 1)
    n = (cand >= 0).sum(1)
    r, k = np.nonzero(cand >= 0)
    u2t = torch.sparse_coo_tensor(np.stack([r, cand[r, k]]), 1.0 / n[r], (len(cells), U)).coalesce().double()
    mm = lambda a: torch.sparse.mm(u2t, a.coalesce().double()).coalesce().float()
    return mm(same), mm(tou)
