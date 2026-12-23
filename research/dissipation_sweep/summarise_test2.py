"""test2 (pilot2 network, dissipation 1.3e-3): per strength, the astray days, the worst |z| of each variable at days 60, 120, 164, 250, 364 (members' max)
and where it is, plus the variability check (variability.py) on the same runs."""
import os, sys, glob, torch, numpy as np
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
from Experiment import native_pool as pool
R = "/scratch/pawsey0364/txs156/OM2-emulator/native/freerun/" + os.environ.get("TEST", "test2_u01200_1981") + "/"
grid = nat.Grid(pool.MONTHLY_PATH, pool.WEATHER_PATH, pool.RESTORE_TARGET_PATH)
H, W = grid.mask.shape; cells = np.asarray(grid.ocean_cells)
lat = np.repeat(grid.latitude, W)[cells]; lon = (np.tile(grid.longitude, H)[cells] + 180) % 360 - 180
runs = {}
for f in sorted(glob.glob(R + "member_*.pt")):
    m = torch.load(f, weights_only=False); runs.setdefault(m["dissipation"], []).append(m)
names = ["heat", "salt", "SST", "SSS", "u", "v"]
for k in sorted(runs):
    ms = runs[k]; d0 = ms[0]["first_day"]
    a = [x["astray_day"] - d0 for x in ms if x["astray_day"] >= 0]
    print(f"\n=== kappa {k:.2e}: astray {len(a)}/{len(ms)}" + (f" (days {min(a)}-{max(a)})" if a else ""))
    P = torch.stack([x["peak"] for x in ms]).numpy(); C = torch.stack([x["peak_cell"] for x in ms]).numpy()
    for day in (60, 120, 164, 250, 364):
        if day >= P.shape[1]: continue
        b = P[:, day].argmax(0)
        print(f"  day {day:3d}: " + "  ".join(f"{names[v]} {P[b[v], day, v]:.1f}@{lat[C[b[v], day, v]]:.0f},{lon[C[b[v], day, v]]:.0f}" for v in range(6)))
