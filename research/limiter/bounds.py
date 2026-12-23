"""At a free run's blow-up: would a maximum principle on column-mean T and S (content / (rho0 [cp] depth)) have caught
it? For the worst cells: the emulator's column means against its neighbours' column means and surface values, and
ACCESS-OM2's on the same day."""
import sys
from pathlib import Path
import numpy as np
import torch
import xarray as xr
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
from Experiment import native_pool as pool

RUN = Path(sys.argv[1]); LAG = int(sys.argv[2]) if len(sys.argv) > 2 else 1     # days before going astray
grid = nat.Grid(pool.MONTHLY_PATH, pool.WEATHER_PATH, pool.RESTORE_TARGET_PATH)
norm = nat.Normalisation(torch.load(nat.NATIVE_CACHE / "normalisation.pt", weights_only=False))
import os
if os.environ.get("DEPTH") == "ht":
    D = torch.as_tensor(torch.load(nat.SURFACE_TIE_PATH, weights_only=False)["depth"]).double().numpy()
else:   # effective depth: the cell's mean salt content (the normalisation's fit, over a year) / (rho0 x 35 psu)
    m, _ = norm.state(torch.arange(0, 365 * nat.STEPS_PER_DAY, nat.STEPS_PER_DAY) + nat.year_start_step(1975))
    D = (m[:, 1].mean(0) / (nat.RHO0 * 35.0)).numpy()
print("depth:", os.environ.get("DEPTH", "effective"))
with xr.open_dataset(pool.GRID_PATH) as g:
    lat = g["geolat_t"].values.ravel()[grid.ocean_cells]; lon = g["geolon_t"].values.ravel()[grid.ocean_cells]
ny, nx = grid.mask.shape
index = np.full(ny * nx, -1); index[grid.ocean_cells] = np.arange(len(grid.ocean_cells))
index = index.reshape(ny, nx)
rows, cols = np.divmod(grid.ocean_cells, nx)

def neighbours(k):
    r, c = rows[k], cols[k]
    out = [index[r, (c + 1) % nx], index[r, (c - 1) % nx]]
    if r + 1 < ny: out.append(index[r + 1, c])
    if r > 0: out.append(index[r - 1, c])
    return [j for j in out if j >= 0]

def physical(z, day):
    mean, std = norm.state(torch.tensor([day * nat.STEPS_PER_DAY + nat.STEPS_PER_DAY // 2]))
    return (torch.as_tensor(z).double()[None] * std + mean)[0].numpy()

def means(x):      # (6, N) physical -> column-mean T, S, SST, SSS
    return x[0] / (nat.RHO0 * nat.CP0 * D), x[1] / (nat.RHO0 * D), x[2], x[3]

a = torch.load(sorted(RUN.glob("astray_member_*.pt"))[0], weights_only=False)
day = a["day"] - LAG                       # ring[-1] is the day before the one it went astray on
ring = a["ring"]
z = ring[-LAG].numpy()
years = sorted({int(nat.step_year(np.array([day * nat.STEPS_PER_DAY]))[0])} | {int(nat.step_year(np.array([day * nat.STEPS_PER_DAY]))[0]) - 1})
data = pool.TrainData(years, grid, norm, "cpu")
truth_z = data.day_z(torch.tensor([day]))[0].numpy()
E, T = means(physical(z, day)), means(physical(truth_z, day))
print(f"astray day {a['day']}, looking at day {day} ({np.datetime64(f'{nat.FIRST_YEAR}-01-01') + day})")
worst = []
for v in (0, 1):
    for k in np.argsort(-np.abs(z[v] - truth_z[v]))[:12]:
        if all(abs(lat[k] - lat[j]) + abs(lon[k] - lon[j]) > 1.5 for j in worst): worst.append(k)
for k in worst[:6]:
    nb = neighbours(k)
    print(f"\ncell {lat[k]:.1f},{lon[k]:.1f} depth {D[k]:.0f} m (neighbours' depths {', '.join(f'{D[j]:.0f}' for j in nb)}); z heat {z[0,k]:+.0f} salt {z[1,k]:+.0f}")
    for name, i in (("T", 0), ("S", 1)):
        s = i + 2
        lo_e = min([E[s][k]] + [min(E[i][j], E[s][j]) for j in nb]); hi_e = max([E[s][k]] + [max(E[i][j], E[s][j]) for j in nb])
        lo_t = min([T[s][k]] + [min(T[i][j], T[s][j]) for j in nb]); hi_t = max([T[s][k]] + [max(T[i][j], T[s][j]) for j in nb])
        print(f"  column-mean {name}: emulator {E[i][k]:8.3f} (its neighbours' col means {', '.join(f'{E[i][j]:.3f}' for j in nb)}; "
              f"surface here {E[s][k]:.3f}) | ACCESS-OM2 {T[i][k]:8.3f} (neighbours {', '.join(f'{T[i][j]:.3f}' for j in nb)}; surface {T[s][k]:.3f})")
        print(f"     bounds from neighbours (col means, surfaces) and own surface: emulator [{lo_e:.3f}, {hi_e:.3f}]  ACCESS-OM2 [{lo_t:.3f}, {hi_t:.3f}]"
              f"  -> emulator cell {'OUTSIDE' if not lo_e - 1e-9 <= E[i][k] <= hi_e + 1e-9 else 'inside'}; truth cell {'OUTSIDE' if not lo_t - 1e-9 <= T[i][k] <= hi_t + 1e-9 else 'inside'}")
# how often is ACCESS-OM2 itself outside the bounds (the principle's false-alarm rate on the truth)?
out = {0: 0, 1: 0}; far = {0: 0, 1: 0}
for k in range(len(D)):
    nb = neighbours(k)
    if not nb or D[k] <= 1: continue
    for i in (0, 1):
        s = i + 2
        lo = min(min(T[i][j], T[s][j]) for j in nb); hi = max(max(T[i][j], T[s][j]) for j in nb)
        lo, hi = min(lo, T[s][k]), max(hi, T[s][k])
        out[i] += not (lo - 1e-9 <= T[i][k] <= hi + 1e-9)
        far[i] += (T[i][k] > hi + (hi - lo) + 1e-9) or (T[i][k] < lo - (hi - lo) - 1e-9)
print(f"\nACCESS-OM2 on that day: cells whose column mean lies outside its neighbours' (col means, surfaces) and own surface range: "
      f"T {out[0]} S {out[1]} of {len(D)}; more than one bound-width outside: T {far[0]} S {far[1]}")
