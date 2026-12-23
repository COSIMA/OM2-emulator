"""Free run (sweep2, kappa 1.3e-3, member 0) against ACCESS-OM2, monthly 1981, at the cells whose columns still drift:
the surface state and the fluxes there."""
import sys, glob, torch, numpy as np
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
from Experiment import native_pool as pool
R = "/scratch/pawsey0364/txs156/OM2-emulator/native/freerun/"
grid = nat.Grid(pool.MONTHLY_PATH, pool.WEATHER_PATH, pool.RESTORE_TARGET_PATH)
H, W = grid.mask.shape; cells = np.asarray(grid.ocean_cells)
lat = np.repeat(grid.latitude, W)[cells]; lon = (np.tile(grid.longitude, H)[cells] + 180) % 360 - 180
A = torch.load(R + "accessom2_1981_2005/accessom2.pt", weights_only=False)["monthly"][:12].numpy()
m = next(x for x in (torch.load(f, weights_only=False) for f in sorted(glob.glob(R + "sweep2_u01200_1981/member_*.pt"))) if abs(x["dissipation"] - 1.3e-3) < 1e-6)
X = m["monthly"].numpy(); names = m["globals"]
for la, lo in [(86.6, -74.5), (87.1, -74.5), (62.9, 21.5), (89.8, -122.5), (89.8, -58.5)]:
    i = int(np.argmin((lat - la) ** 2 + (lon - lo) ** 2))
    print(f"\n== {lat[i]:.1f},{lon[i]:.1f}   (ACCESS-OM2 | free run, months 1-12)")
    for v in range(8):
        print(f"  {names[v][:22]:22s} " + " ".join(f"{A[mo, v, i]:.3g}|{X[mo, v, i]:.3g}" for mo in range(0, 12, 2)))
