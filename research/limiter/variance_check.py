"""Does ACCESS-OM2's transport ever build local contrasts? Each step: its transport T = the column change minus surface
flux and prescribed part (as NativeStep splits it, truth_check.py). Each cell's contrast e = its column mean minus the
mean of its ocean neighbours (E, W, N, S); does T make |e| grow? Per step and variable: the fraction of cells whose
contrast T grows, and the local variance production sum V (e_after^2 - e_rest^2) / sum V e_rest^2 (V = cell volume,
from the effective depth): real advection and mixing move or destroy tracer variance, never make it.
    python variance_check.py YEAR STRIDE"""
import sys
import torch
import xarray as xr
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
from Experiment import native_pool as pool

YEAR, STRIDE = int(sys.argv[1]), int(sys.argv[2])
torch.set_num_threads(16)
grid = nat.Grid(pool.MONTHLY_PATH, pool.WEATHER_PATH, pool.RESTORE_TARGET_PATH)
norm = nat.Normalisation(torch.load(nat.NATIVE_CACHE / "normalisation.pt", weights_only=False))
c = nat.NativeCoupler(grid, norm, "cpu")
faces = nat.FaceTransport(c.mask.cpu())
mouth = nat.river_mouths(c).double()
area = c.cell_area.double()
weight = area / area.sum()
mean_salt, _ = norm.state(torch.arange(0, 365 * nat.STEPS_PER_DAY, nat.STEPS_PER_DAY) + nat.year_start_step(1975))
D = (mean_salt[:, 1].mean(0) / (nat.RHO0 * nat.S_REF)).double()
cap = nat.RHO0 * D * torch.tensor([nat.CP0, 1.0], dtype=torch.float64)[:, None]
V = area * D
with xr.open_dataset(pool.GRID_PATH) as g:
    lat = g["geolat_t"].values.ravel()[grid.ocean_cells]; lon = g["geolon_t"].values.ravel()[grid.ocean_cells]
east, north = faces.east > 0, faces.north > 0
links = [(-1, -1, east), (1, -1, torch.roll(faces.east, 1, -1) > 0), (-1, -2, north), (1, -2, torch.roll(faces.north, 1, -2) > 0)]


def contrast(x):
    """(2, N) column means -> (2, N) minus the mean of each cell's ocean neighbours (0 where it has none)."""
    g = c.to_grid(x[None])[0]
    s, n = torch.zeros_like(g), torch.zeros_like(g)
    for shift, dim, face in links:
        s += torch.roll(g, shift, dim) * face
        n += face.to(g.dtype)
    e = torch.where(n > 0, g - s / n.clamp(min=1), torch.zeros_like(g))
    return c.at_ocean(e[None])[0]


data = torch.load(nat.NATIVE_CACHE / f"year_{YEAR}.pt", weights_only=False, mmap=True)
first, S = data["first_step"], data["state"].shape[0]
N = V.shape[0]
grow = torch.zeros(2, N, dtype=torch.float64)
production, base, frac = [], [], []
ross = int(((torch.tensor(lat) + 77.1).abs() + (torch.tensor(lon) + 195.5).abs()).argmin())
ross_T, ross_F = torch.zeros(2, dtype=torch.float64), torch.zeros(2, dtype=torch.float64)
n = 0
for k in range(1, S, STRIDE):
    s = torch.tensor([first + k])
    x0, x1 = data["state"][k - 1].double(), data["state"][k].double()
    F = data["coupled"][k].double()[[0, 4]]
    mean, _ = norm.state(s); mean_b, _ = norm.state(s - 1)
    fm = norm.flux(s)[0, [0, 4]].double()
    prescribed = (mean[0, :2] - mean_b[0, :2] - nat.STEP_SECONDS * fm) - nat.STEP_SECONDS * (F - fm) * mouth
    prescribed = prescribed - (prescribed * weight).sum(-1, keepdim=True)
    rest = x0[:2] + nat.STEP_SECONDS * F + prescribed
    e_rest, e_after = contrast(rest / cap), contrast(x1[:2] / cap)
    g = (e_after.abs() > e_rest.abs()).double()
    grow += g
    frac.append(g.mean(-1))
    production.append((V * (e_after ** 2 - e_rest ** 2)).sum(-1))
    base.append((V * e_rest ** 2).sum(-1))
    ross_T += (x1[:2] - rest)[:, ross] * STRIDE
    ross_F += (rest - x0[:2])[:, ross] * STRIDE
    n += 1
    if n % 50 == 0:
        print(f"{n} steps", flush=True)
production, base, frac = torch.stack(production), torch.stack(base), torch.stack(frac)
rel = production / base
print(f"ACCESS-OM2 {YEAR}: {n} steps (every {STRIDE}th), {N} cells. Contrast e = column mean minus its neighbours' mean")
for v, name in enumerate(("heat", "salt")):
    r = rel[:, v]
    print(f"  {name}: cells whose |contrast| the transport grows: {float(frac[:, v].mean()):.1%} a step (range {float(frac[:, v].min()):.1%}-{float(frac[:, v].max()):.1%})")
    print(f"        local variance production by transport, per step / local variance: median {float(r.median()):+.2e}, "
          f"mean {float(r.mean()):+.2e}; steps with net production > 0: {float((r > 0).double().mean()):.1%}")
    f = grow[v] / n
    print(f"        cells whose contrast transport grows on > 50% of steps: {int((f > 0.5).sum())}; > 75%: {int((f > 0.75).sum())}")
    worst = torch.argsort(-f)[:6].tolist()
    print("        most often: " + "  ".join(f"{lat[i]:.1f},{lon[i]:.1f} ({float(D[i]):.0f} m): {float(f[i]):.0%}" for i in worst))
print(f"  Ross Sea polynya cell {lat[ross]:.1f},{lon[ross]:.1f} ({float(D[ross]):.0f} m): contrast grown on {float(grow[1, ross] / n):.0%} (salt), "
      f"{float(grow[0, ross] / n):.0%} (heat) of steps; year's salt change by surface+prescribed {float(ross_F[1]):+.3g}, by transport {float(ross_T[1]):+.3g} kg/m2")
torch.save({"grow": grow / n, "rel": rel, "frac": frac, "lat": lat, "lon": lon, "depth": D}, f"/scratch/pawsey0364/txs156/OM2-emulator/research/limiter/variance_{YEAR}.pt")
