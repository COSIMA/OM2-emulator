"""Does ACCESS-OM2 obey the transport limiter's bound (native.LIMIT_MARGIN, FaceTransport.limit)? For ACCESS-OM2's
own steps: the column change minus the surface flux and the prescribed part (as NativeStep splits it) is its
transport; the limiter would trim it where it carries the column past its room (the range of its own and its
neighbours' column means and surfaces at the step before, widened by m x the range). Fraction of ocean cell-steps
it would trim, per margin m, by depth, and the cells it trims most. (Net transport per cell: the limiter itself
trims per face, against the incoming or outgoing total, so on the emulator it counts somewhat more.)
    python truth_check.py YEAR STRIDE"""
import sys
import numpy as np
import torch
import xarray as xr
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
from Experiment import native_pool as pool

YEAR, STRIDE = int(sys.argv[1]), int(sys.argv[2])


def neighbour_only(faces, lo, hi, big=1e30):
    """(B, C, H, W) -> the min of lo and max of hi over each cell's ocean neighbours only (+-big if none)."""
    out_lo, out_hi = torch.full_like(lo, big), torch.full_like(hi, -big)
    west = torch.roll(faces.east, 1, -1) > 0
    south = torch.roll(faces.north, 1, -2) > 0
    for shift, dim, face in ((-1, -1, faces.east > 0), (1, -1, west), (-1, -2, faces.north > 0), (1, -2, south)):
        out_lo = torch.where(face, torch.minimum(out_lo, torch.roll(lo, shift, dim)), out_lo)
        out_hi = torch.where(face, torch.maximum(out_hi, torch.roll(hi, shift, dim)), out_hi)
    fold = faces.fold > 0
    out_lo[:, :, -1] = torch.where(fold, torch.minimum(out_lo[:, :, -1], lo[:, :, -1][:, :, faces.mirror]), out_lo[:, :, -1])
    out_hi[:, :, -1] = torch.where(fold, torch.maximum(out_hi[:, :, -1], hi[:, :, -1][:, :, faces.mirror]), out_hi[:, :, -1])
    return out_lo, out_hi


MARGINS = [0.0, 0.1, 0.25, 0.5, 1.0]          # self-inclusive bounds (as native.LIMIT_MARGIN now)
EXCL = [0.0, 0.25, 0.5, 1.0, 2.0]               # self-exclusive: neighbours' col means and surfaces and the cell's own
                                                # surface, widened by m x that range; the cell's own column mean not in it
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
cap = nat.RHO0 * D * torch.tensor([nat.CP0, 1.0], dtype=torch.float64)[:, None]            # (2, N)
with xr.open_dataset(pool.GRID_PATH) as g:
    lat = g["geolat_t"].values.ravel()[grid.ocean_cells]; lon = g["geolon_t"].values.ravel()[grid.ocean_cells]
data = torch.load(nat.NATIVE_CACHE / f"year_{YEAR}.pt", weights_only=False, mmap=True)
first = data["first_step"]
S = data["state"].shape[0]
N = len(grid.ocean_cells)
count = {m: torch.zeros(2, N, dtype=torch.float64) for m in MARGINS}
removed = {m: torch.zeros(2, dtype=torch.float64) for m in MARGINS}
count_x = {m: torch.zeros(2, N, dtype=torch.float64) for m in EXCL}
removed_x = {m: torch.zeros(2, dtype=torch.float64) for m in EXCL}
big = 1e30
moved = torch.zeros(2, dtype=torch.float64)
n = 0
for k in range(1, S, STRIDE):
    s = torch.tensor([first + k])
    x0, x1 = data["state"][k - 1].double(), data["state"][k].double()                      # (6, N) physical
    F = data["coupled"][k].double()[[0, 4]]                                                 # (2, N)
    mean, _ = norm.state(s); mean_b, _ = norm.state(s - 1)
    fm = norm.flux(s)[0, [0, 4]].double()
    prescribed = (mean[0, :2] - mean_b[0, :2] - nat.STEP_SECONDS * fm) - nat.STEP_SECONDS * (F - fm) * mouth
    prescribed = prescribed - (prescribed * weight).sum(-1, keepdim=True)
    rest = x0[:2] + nat.STEP_SECONDS * F + prescribed
    T = x1[:2] - rest                                                                       # transport, per m2
    cm, surf = x0[:2] / cap, x0[2:4]
    lo, hi = faces.neighbour_range(c.to_grid(torch.minimum(cm, surf)[None]).double(), c.to_grid(torch.maximum(cm, surf)[None]).double())
    lo, hi = c.at_ocean(lo)[0], c.at_ocean(hi)[0]
    moved += (T.abs() * area).sum(-1)
    # self-exclusive: the neighbours' range (their col means and surfaces), then the cell's own surface
    xlo, xhi = neighbour_only(faces, c.to_grid(torch.minimum(cm, surf)[None]).double(), c.to_grid(torch.maximum(cm, surf)[None]).double())
    xlo, xhi = c.at_ocean(xlo)[0], c.at_ocean(xhi)[0]
    has = xlo < big / 2
    xlo, xhi = torch.minimum(xlo, surf), torch.maximum(xhi, surf)
    for m in EXCL:
        l, h = xlo - m * (xhi - xlo), xhi + m * (xhi - xlo)
        up, down = (h * cap - rest).clamp(min=0), (rest - l * cap).clamp(min=0)
        excess = torch.where(T > 0, (T - up).clamp(min=0), (-T - down).clamp(min=0)) * has
        count_x[m] += (excess > 0).double()
        removed_x[m] += (excess * area).sum(-1)
    for m in MARGINS:
        l, h = lo - m * (hi - lo), hi + m * (hi - lo)
        up, down = (h * cap - rest).clamp(min=0), (rest - l * cap).clamp(min=0)
        excess = torch.where(T > 0, (T - up).clamp(min=0), (-T - down).clamp(min=0))
        count[m] += (excess > 0).double()
        removed[m] += (excess * area).sum(-1)
    n += 1
    if n % 10 == 0:
        print(f"{n} steps", flush=True)
print(f"ACCESS-OM2 {YEAR}: {n} steps (every {STRIDE}th), {N} ocean cells; transport from each step's column change "
      f"minus surface flux and prescribed part")
print("margin   cell-steps trimmed (heat, salt)   cells trimmed on >1% of steps   transport removed (share of all |transport|)")
for m in MARGINS:
    f = count[m] / n
    print(f"  {m:4.2f}    {float(f[0].mean()):.2e}  {float(f[1].mean()):.2e}         {int((f[0] > 0.01).sum()):6d} {int((f[1] > 0.01).sum()):6d}"
          f"          {float(removed[m][0] / moved[0]):.2e}  {float(removed[m][1] / moved[1]):.2e}")
print("self-exclusive margin   cell-steps trimmed (heat, salt)   cells trimmed on >1% of steps   transport removed")
for m in EXCL:
    f = count_x[m] / n
    print(f"  {m:4.2f}    {float(f[0].mean()):.2e}  {float(f[1].mean()):.2e}         {int((f[0] > 0.01).sum()):6d} {int((f[1] > 0.01).sum()):6d}"
          f"          {float(removed_x[m][0] / moved[0]):.2e}  {float(removed_x[m][1] / moved[1]):.2e}")
f = count[0.0] / n
Dn = D.numpy()
for lo_, hi_ in ((0, 100), (100, 500), (500, 2000), (2000, 7000)):
    sel = (Dn >= lo_) & (Dn < hi_)
    print(f"  margin 0, effective depth {lo_}-{hi_} m ({sel.sum()} cells): trimmed heat {float(f[0][sel].mean()):.2e}, salt {float(f[1][sel].mean()):.2e}")
for v, name in enumerate(("heat", "salt")):
    worst = torch.argsort(-f[v])[:8].tolist()
    print(f"  {name} most trimmed (margin 0): " + "  ".join(f"{lat[k]:.1f},{lon[k]:.1f} ({Dn[k]:.0f} m): {float(f[v, k]):.0%}" for k in worst))
torch.save({"count": {m: count[m] / n for m in MARGINS}, "lat": lat, "lon": lon, "depth": Dn}, f"/scratch/pawsey0364/txs156/OM2-emulator/research/limiter/truth_check_{YEAR}.pt")
