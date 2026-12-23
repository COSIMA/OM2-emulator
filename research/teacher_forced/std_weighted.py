"""Offline: the teacher-forced transport error if the step removed its global mean in proportion to each column's
std (uniform in z) instead of uniformly per m2. Linear in the saved mean maps (std at mid-year)."""
import sys, torch, numpy as np
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
from Experiment import native_pool as pool
grid = nat.Grid(pool.MONTHLY_PATH, pool.WEATHER_PATH, pool.RESTORE_TARGET_PATH)
A = grid.area; m = torch.load(f"{sys.argv[1]}/maps.pt", weights_only=False); glat, glon = m["glat"], m["glon"]
norm = nat.Normalisation(torch.load(nat.NATIVE_CACHE / "normalisation.pt", weights_only=False))
regions = {"Arctic >66N": glat > 66, "central >80N": glat > 80, "Canadian Archipelago": (glat > 66) & (glat < 84) & (glon > -130) & (glon < -60),
           "Kara/Siberian": (glat > 66) & (glat <= 80) & (glon >= 60), "Nordic/Barents": (glat > 66) & (glat <= 80) & (glon > -30) & (glon < 60),
           "50-66N": (glat > 50) & (glat <= 66), "tropics 20S-20N": np.abs(glat) < 20, "Southern <50S": glat < -50}
for key, year in (("1981_fp16", 1981), ("1978_fp16", 1978)):
    _, std = norm.state(torch.tensor([nat.year_start_step(year) + 200 * nat.STEPS_PER_DAY])); std = std[0, :2].numpy()
    x = {k: v.numpy() for k, v in m["maps"][key].items()}
    pre = x["T_clim"] + x["L_std"] + x["mouth"]
    uniform = pre - (pre * A).sum(-1, keepdims=True) / A.sum()
    weighted = pre - std * (pre * A).sum(-1, keepdims=True) / (std * A).sum(-1, keepdims=True)
    print(f"\n== {key}: T error (TW for heat; salt x1e-3 Gkg/s), area-uniform removal (as now) -> std-weighted removal")
    for col, conv in ((0, 1e12), (1, 1e9)):
        print("  HEAT" if col == 0 else "  SALT")
        for r, s in regions.items():
            f = lambda q: (q[col, s] * A[s]).sum() / 5400 / conv
            print(f"    {r:22s} {f(uniform - x['T_true']):+9.2f} -> {f(weighted - x['T_true']):+9.2f}")
        print(f"    rms error over cells (z/step): {np.sqrt(np.average(((uniform - x['T_true'])[col] / std[col]) ** 2, weights=A)):.4f} -> "
              f"{np.sqrt(np.average(((weighted - x['T_true'])[col] / std[col]) ** 2, weights=A)):.4f}")
