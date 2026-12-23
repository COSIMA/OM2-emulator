"""Every cell's heat and salt column in 1981: what the network's change L would have to be, per step, to follow
ACCESS-OM2 (NativeStep's flux form, with the river-mouth transport), as monthly means in units of its output scale
(tendency_std); and how much of it is the flux's departure from its fitted mean, -5400 (F - F_mean) / std."""
import sys, torch, numpy as np
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
from Experiment import native_pool as pool
torch.set_num_threads(32)
grid = nat.Grid(pool.MONTHLY_PATH, pool.WEATHER_PATH, pool.RESTORE_TARGET_PATH)
norm = nat.Normalisation(torch.load(nat.NATIVE_CACHE / "normalisation.pt", weights_only=False))
c = nat.NativeCoupler(grid, norm, torch.device("cpu"))
mouth = nat.river_mouths(c).double()
H, W = grid.mask.shape; cells = np.asarray(grid.ocean_cells); N = len(cells)
lat = np.repeat(grid.latitude, W)[cells]; lon = (np.tile(grid.longitude, H)[cells] + 180) % 360 - 180
y = torch.load(nat.NATIVE_CACHE / "year_1981.pt", weights_only=False, mmap=True)
S, s0 = y["state"].shape[0], nat.year_start_step(1981)
scale = norm.tendency_std.flatten()[:2].double()
print("tendency_std of the columns:", scale.tolist(), flush=True)
month_of = (np.datetime64("1981-01-01") + (np.arange(S) // nat.STEPS_PER_DAY)).astype("datetime64[M]").astype(int) % 12
need_sum = torch.zeros(12, 2, N, dtype=torch.float64); flux_sum = torch.zeros(12, 2, N, dtype=torch.float64); count = np.zeros(12)
prev = y["start"][:2].double()
CH = 160
for k in range(0, S, CH):
    sl = slice(k, min(k + CH, S)); steps = torch.arange(sl.start, sl.stop) + s0
    X = y["state"][sl, :2].double(); F = y["coupled"][sl][:, [0, 4]].double()
    before = torch.cat([prev[None], X[:-1]]); prev = X[-1]
    mean, std = norm.state(steps); mean, std = mean[:, :2], std[:, :2]
    mean_b = norm.state(steps - 1)[0][:, :2]
    fm = norm.flux(steps)[:, [0, 4]]
    dep = nat.STEP_SECONDS * (F - fm) * (1 - mouth)              # the departure the column has to absorb (not at mouths)
    need = ((X - before) - (mean - mean_b) - dep) / std / scale[None, :, None]
    flux_part = -dep / std / scale[None, :, None]
    for m in np.unique(month_of[sl]):
        sel = torch.from_numpy(month_of[sl] == m)
        need_sum[m] += need[sel].sum(0); flux_sum[m] += flux_part[sel].sum(0); count[m] += int(sel.sum())
need = need_sum / torch.from_numpy(count)[:, None, None]; flux = flux_sum / torch.from_numpy(count)[:, None, None]
torch.save({"need": need, "flux": flux}, "/scratch/pawsey0364/txs156/OM2-emulator/research/dissipation_sweep/column_scan.pt")
for col, name in enumerate(["heat", "salt"]):
    worst = need[:, col].abs().amax(0)
    print(f"\n== {name} column: cells whose monthly-mean needed L passes 3 / 10 / 30 output units: "
          f"{int((worst > 3).sum())} / {int((worst > 10).sum())} / {int((worst > 30).sum())}")
    for i in torch.argsort(worst, descending=True)[:15].tolist():
        m = int(need[:, col, i].abs().argmax())
        print(f"   {lat[i]:6.1f} {lon[i]:7.1f}  max |L| {float(worst[i]):6.1f} (month {m + 1}: L {float(need[m, col, i]):+7.1f}, "
              f"of it flux departure {float(flux[m, col, i]):+7.1f})  mouth {bool(mouth[i])}")
for la, lo in [(86.5, -74.0), (87.0, -74.0), (63.0, 22.0), (89.9, -122.0)]:
    i = int(np.argmin((lat - la) ** 2 + (lon - lo) ** 2))
    print(f"\n{lat[i]:.1f},{lon[i]:.1f}: monthly L heat " + " ".join(f"{float(v):+.1f}" for v in need[:, 0, i])
          + "\n            of it flux " + " ".join(f"{float(v):+.1f}" for v in flux[:, 0, i])
          + "\n        monthly L salt " + " ".join(f"{float(v):+.1f}" for v in need[:, 1, i])
          + "\n            of it flux " + " ".join(f"{float(v):+.1f}" for v in flux[:, 1, i]))
