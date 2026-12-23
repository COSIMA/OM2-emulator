"""The Amazon-mouth heat column in 1981: ACCESS-OM2's own budget per step at the drifting cells (flux in, transport
out, as the native step's flux form splits it) against what the free run applied (its monthly flux)."""
import sys, glob, torch, numpy as np
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
from Experiment import native_pool as pool
R = "/scratch/pawsey0364/txs156/OM2-emulator/native/freerun/"
grid = nat.Grid(pool.MONTHLY_PATH, pool.WEATHER_PATH, pool.RESTORE_TARGET_PATH)
H, W = grid.mask.shape; cells = np.asarray(grid.ocean_cells)
lat = np.repeat(grid.latitude, W)[cells]; lon = (np.tile(grid.longitude, H)[cells] + 180) % 360 - 180
norm = nat.Normalisation(torch.load(nat.NATIVE_CACHE / "normalisation.pt", weights_only=False))
y = torch.load(nat.NATIVE_CACHE / "year_1981.pt", weights_only=False, mmap=True)
S = y["state"].shape[0]; s0 = nat.year_start_step(1981)
member = next(x for x in (torch.load(f, weights_only=False) for f in sorted(glob.glob(R + "sweep_u01200_1981/member_*.pt"))) if x["dissipation"] == 0)
acc = torch.load(R + "accessom2_1981_2005/accessom2.pt", weights_only=False)["monthly"][:12]
print("tendency_std (heat column):", norm.tendency_std[0].flatten()[:1] if norm.tendency_std.ndim else norm.tendency_std, flush=True)
for la, lo in [(0.5, -49.5), (-0.5, -49.5), (1.5, -49.5), (0.5, -48.5)]:
    c = int(np.argmin((lat - la) ** 2 + (lon - lo) ** 2))
    X = y["state"][:, 0, c].double(); F = y["coupled"][:, 0, c].double()
    steps = torch.arange(S) + s0
    mean, std = norm.state(steps); mean, std = mean[:, 0, c], std[:, 0, c]
    fm = norm.flux(steps)[:, 0, c]
    T = torch.cat([torch.zeros(1), X[1:] - X[:-1] - nat.STEP_SECONDS * F[1:]])        # true transport per step
    Tclim = torch.cat([torch.zeros(1), mean[1:] - mean[:-1]]) - nat.STEP_SECONDS * fm  # what the step assumes
    need = (T - Tclim) / std                                                           # the network's L, z per step
    z = (X - mean) / std
    print(f"\n== cell {lat[c]:.1f},{lon[c]:.1f}  std {float(std.mean()):.3g} J/m2; ACCESS-OM2 z range {float(z.min()):.1f}..{float(z.max()):.1f}")
    print("  month: flux ACCESS W/m2 | flux fitted mean | free-run flux | true transport W/m2 | climatological transport | needed L z/step (mean, rms)")
    for m in range(6):
        sl = slice(int(m * S / 12), int((m + 1) * S / 12))
        print(f"  {m + 1:2d}: {float(F[sl].mean()):9.1f} | {float(fm[sl].mean()):9.1f} | {float(member['monthly'][m, 6, c]):9.1f} | "
              f"{float(T[sl].mean() / nat.STEP_SECONDS):9.1f} | {float(Tclim[sl].mean() / nat.STEP_SECONDS):9.1f} | "
              f"{float(need[sl].mean()):+.3f} {float(need[sl].pow(2).mean().sqrt()):.3f}")
