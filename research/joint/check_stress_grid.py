# stress_grid.tut against research/coupling/stress_test.py's numpy t_to_u + ingest.u_to_t on random fields
import sys, numpy as np, torch, xarray as xr
sys.path.insert(0, "/scratch/pawsey0364/txs156/OM2-emulator/research/ice")
from ingest import u_to_t
import stress_grid
mask = np.isfinite(xr.open_dataset("/scratch/pawsey0364/txs156/OM2-emulator/data/1deg_ocean_heat_emulator_data_v5.nc")["total_surface_heat_flx"].isel(time=0).values)
cells = np.flatnonzero(mask.ravel()); H, W = mask.shape
m = stress_grid.tut(cells, mask)
x = torch.randn(3, len(cells))
g = np.full((3, H * W), np.nan); g[:, cells] = x.numpy(); g = g.reshape(3, H, W)
north = lambda a: np.concatenate([a[:, 1:], np.full_like(a[:, :1], np.nan)], 1)
c = np.stack([g, np.roll(g, -1, -1), north(g), north(np.roll(g, -1, -1))]); n = np.isfinite(c).sum(0)
u = np.where(n == 4, np.nansum(c, 0) / 4, np.nan)
ref = np.nan_to_num(u_to_t(u).reshape(3, -1)[:, cells])
got = stress_grid.apply(m, x).numpy()
print("nnz", m._nnz(), "max |diff|", np.abs(got - ref).max(), "rms ref", np.sqrt((ref ** 2).mean()))
