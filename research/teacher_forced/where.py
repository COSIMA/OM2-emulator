"""Where the network's global-mean heat and salt change (L x std) comes from: its sum by latitude band, and the share
of the -4,600 TW in the cells holding most of it; the column std there against the Arctic's."""
import sys, torch, numpy as np
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
from Experiment import native_pool as pool
grid = nat.Grid(pool.MONTHLY_PATH, pool.WEATHER_PATH, pool.RESTORE_TARGET_PATH)
A = grid.area
m = torch.load(f"{sys.argv[1]}/maps.pt", weights_only=False)
glat, glon = m["glat"], m["glon"]
norm = nat.Normalisation(torch.load(nat.NATIVE_CACHE / "normalisation.pt", weights_only=False))
_, std = norm.state(torch.tensor([nat.year_start_step(1981) + 180 * nat.STEPS_PER_DAY]))
std = std[0, :2].numpy()
for key in ("1981_fp16", "1978_fp16"):
    L = m["maps"][key]["L_std"].numpy(); err = (m["maps"][key]["T_emu"] - m["maps"][key]["T_true"]).numpy()
    print(f"\n== {key}")
    for col, name, conv in ((0, "heat TW", 1e12), (1, "salt", 1e9)):
        tot = (L[col] * A).sum() / 5400 / conv
        print(f"  {name}: network L*std global sum {tot:+.0f}; by latitude band:")
        for lo, hi in [(-90, -50), (-50, -20), (-20, -5), (-5, 5), (5, 20), (20, 50), (50, 66), (66, 91)]:
            s = (glat >= lo) & (glat < hi)
            print(f"    {lo:4d}..{hi:3d}: L*std {(L[col, s] * A[s]).sum() / 5400 / conv:+9.1f}  ({(L[col, s] * A[s]).sum() / (L[col] * A).sum():5.0%} of it; "
                  f"{A[s].sum() / A.sum():4.0%} of area)  median column std {np.median(std[col, s]):.3g}")
        contrib = L[col] * A
        order = np.argsort(contrib)
        neg = contrib[contrib < 0].sum()
        k = np.searchsorted(np.cumsum(contrib[order]) / neg, 0.5) + 1
        print(f"    half of the negative part in the {k} most negative cells; the 10 most: "
              + "  ".join(f"{glat[i]:.0f},{glon[i]:.0f}" for i in order[:10]))
        # what the area-uniform correction does in z units: Arctic vs tropics
        corr = -tot * conv * 5400 / A.sum()                              # per m2 per step
        for r, s in (("Arctic >66N", glat > 66), ("tropics 20S-20N", np.abs(glat) < 20)):
            print(f"    uniform correction {corr:+.3g} per m2 per step = {np.median(corr / std[col, s]):+.2e} z/step (median) in {r};"
                  f" a year: {np.median(corr / std[col, s]) * 5840:+.1f} z")
