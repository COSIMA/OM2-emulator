"""ACCESS-OM2 vs free-run member 0, monthly 1981, at the blow-up hotspots (Amazon mouth, Barents)."""
import sys, torch, numpy as np
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
from Experiment import native_pool as pool
R = "/scratch/pawsey0364/txs156/OM2-emulator/native/freerun/"
grid = nat.Grid(pool.MONTHLY_PATH, pool.WEATHER_PATH, pool.RESTORE_TARGET_PATH)
H, W = len(grid.latitude), len(grid.longitude)
cells = np.asarray(grid.ocean_cells)
lat = np.repeat(grid.latitude, W)[cells]; lon = np.tile(grid.longitude, H)[cells]
lon = (lon + 180) % 360 - 180
a = torch.load(R + "accessom2_1981_2005/accessom2.pt", weights_only=False)
m = torch.load(R + "test_u01200_1981/member_000.pt", weights_only=False)
A, M = a["monthly"][:12].numpy(), m["monthly"].numpy()
names = m["globals"]
boxes = {"Amazon mouth": (-2, 3, -52, -46), "Barents/Nov. Zemlya": (69, 76, 45, 60)}
for box, (la0, la1, lo0, lo1) in boxes.items():
    sel = (lat >= la0) & (lat <= la1) & (lon >= lo0) & (lon <= lo1)
    print(f"\n=== {box}: {sel.sum()} cells; per month: ACCESS-OM2 mean [min,max] | free run mean [min,max]")
    for v in range(2, 8):
        print(f"-- {names[v]}")
        for mo in range(min(7, len(M))):
            x, y = A[mo, v, sel], M[mo, v, sel]
            print(f"  {mo+1:2d}: {x.mean():10.4g} [{x.min():10.4g},{x.max():10.4g}] | {np.nanmean(y):10.4g} [{np.nanmin(y):10.4g},{np.nanmax(y):10.4g}]")
# Global: where ACCESS-OM2's own fluxes are most extreme in 1981
for v in (6, 7):
    x = np.abs(A[:, v]).max(0); i = np.argsort(x)[-5:][::-1]
    print(f"\nACCESS-OM2 largest |{names[v]}| (monthly) in 1981:", [(f"{lat[j]:.1f},{lon[j]:.1f}", f"{x[j]:.3g}") for j in i])
