"""Month by month, the cells where the undamped free run (sweep, kappa 0, member 0) is furthest from ACCESS-OM2 1981,
in units of ACCESS-OM2's own interannual std of that calendar month (1981-2005) at that cell."""
import sys, glob, torch, numpy as np
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
from Experiment import native_pool as pool
R = "/scratch/pawsey0364/txs156/OM2-emulator/native/freerun/"
grid = nat.Grid(pool.MONTHLY_PATH, pool.WEATHER_PATH, pool.RESTORE_TARGET_PATH)
H, W = grid.mask.shape; cells = np.asarray(grid.ocean_cells)
lat = np.repeat(grid.latitude, W)[cells]; lon = (np.tile(grid.longitude, H)[cells] + 180) % 360 - 180
A = torch.load(R + "accessom2_1981_2005/accessom2.pt", weights_only=False)["monthly"].numpy()       # (300, 8, N)
sigma = A.reshape(25, 12, 8, -1).std(0) + 1e-30                                                    # (12, 8, N)
m = next(x for x in (torch.load(f, weights_only=False) for f in sorted(glob.glob(R + "sweep_u01200_1981/member_*.pt"))) if x["dissipation"] == 0)
X = m["monthly"].numpy(); names = m["globals"]
for mo in range(6):
    d = np.abs(X[mo] - A[mo]) / sigma[mo]
    print(f"\n== month {mo + 1}")
    for v in range(8):
        top = np.argsort(np.nan_to_num(d[v], nan=1e9))[-4:][::-1]
        print(f"  {names[v][:22]:22s} " + "  ".join(f"{d[v, i]:.3g}@{lat[i]:.0f},{lon[i]:.0f}" for i in top)
              + f"   | cells > 5 std: {(d[v] > 5).sum()}", flush=True)
