"""The river-mouth cells NativeStep finds, and 1981's flux departure there and elsewhere."""
import sys, torch, numpy as np
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
from Experiment import native_pool as pool
grid = nat.Grid(pool.MONTHLY_PATH, pool.WEATHER_PATH, pool.RESTORE_TARGET_PATH)
norm = nat.Normalisation(torch.load(nat.NATIVE_CACHE / "normalisation.pt", weights_only=False))
c = nat.NativeCoupler(grid, norm, torch.device("cpu"))
m = nat.river_mouths(c).numpy()
H, W = grid.mask.shape; cells = np.asarray(grid.ocean_cells)
lat = np.repeat(grid.latitude, W)[cells]; lon = (np.tile(grid.longitude, H)[cells] + 180) % 360 - 180
print(f"mouth cells: {m.sum()} of {len(m)} ({100 * grid.area[m].sum() / grid.area.sum():.3f}% of the ocean's area)")
groups = {}
for i in np.flatnonzero(m):
    groups.setdefault((round(lat[i] / 5) * 5, round(lon[i] / 5) * 5), []).append(i)
for (la, lo), ii in sorted(groups.items(), key=lambda kv: -len(kv[1])):
    print(f"   ~{la:4d},{lo:5d}: {len(ii)} cells")
for la, lo in [(0.5, -49.5), (-0.2, -49.5), (0.2, -49.5), (1.5, -49.5)]:
    i = int(np.argmin((lat - la) ** 2 + (lon - lo) ** 2)); print(f"   {lat[i]:.1f},{lon[i]:.1f} mouth: {bool(m[i])}")
