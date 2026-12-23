"""The CICE -> MOM stress operators onto MOM's corners themselves (u-cells, not averaged back onto the t-cells), for
the corner-velocity emulator (UGRID_TAU, 2026-12-16): stress_grid_fold.u_ops (the tripole fold row included, exact to
0.04-0.3% there), each u-cell's row at the ocean t-cell index of its (j, i) (u (j, i) is t (j, i)'s north-east corner),
the layout of native/ugrid's velocities; t-cells whose corner is dry get 0."""
import numpy as np
import torch
import stress_grid_fold


def cice_ops_u(cells, mask, tarea, uarea):
    H, W = mask.shape
    index = np.full(H * W, -1)
    index[cells] = np.arange(len(cells))
    same, tou, u_cells = stress_grid_fold.u_ops(cells, mask, tarea, uarea)
    row = index[u_cells]
    assert (row >= 0).all()
    N = len(cells)
    def lift(m):        # (U, N) -> (N, N), u-cell k at row index[u_cells[k]]
        m = m.tocoo()
        return torch.sparse_coo_tensor(np.stack([row[m.row], m.col]), m.data, (N, N)).coalesce().float()
    return lift(same), lift(tou)
