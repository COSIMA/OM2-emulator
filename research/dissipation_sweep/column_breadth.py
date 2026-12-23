"""Are the heat and salt column drifts two bad cells, or the tail of a broad, same-signed drift? Monthly departure of
the ensemble mean from ACCESS-OM2 1981 in units of each cell's normalisation std (as the free runs' |z|), for pilot 3's
1,200-update network (test3) and pilot 2's 900-update one (test2_u00900): its distribution over cells, its sign, the
global (area-weighted) column drift, regional means, and how clustered the worst cells are."""
import os, sys, glob, torch, numpy as np
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
from Experiment import native_pool as pool
R = "/scratch/pawsey0364/txs156/OM2-emulator/native/freerun/"
# KAPPA: only the members of that dissipation strength (the sweeps run 8 strengths x 8 members)
keep = lambda f: "KAPPA" not in os.environ or abs(torch.load(f, weights_only=False)["dissipation"] - float(os.environ["KAPPA"])) < 1e-9
grid = nat.Grid(pool.MONTHLY_PATH, pool.WEATHER_PATH, pool.RESTORE_TARGET_PATH)
H, W = grid.mask.shape; cells = np.asarray(grid.ocean_cells); a = grid.area / grid.area.sum()
lat = np.repeat(grid.latitude, W)[cells]; lon = (np.tile(grid.longitude, H)[cells] + 180) % 360 - 180
norm = nat.Normalisation(torch.load(nat.NATIVE_CACHE / "normalisation.pt", weights_only=False))
mid = np.cumsum([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]) - 15
steps = torch.tensor(nat.year_start_step(1981) + mid * nat.STEPS_PER_DAY)
_, std = norm.state(steps); std = std.numpy()[:, :2]                     # (12, 2, N)
acc = torch.load(R + "accessom2_1981_2005/accessom2.pt", weights_only=False)["monthly"][:12, :2].numpy()
regions = {"Arctic >66N": lat > 66, "N Atl/Pac 30-66N": (lat > 30) & (lat <= 66), "subtrop 10-30N": (lat > 10) & (lat <= 30),
           "tropics 10S-10N": abs(lat) <= 10, "S 10-40S": (lat < -10) & (lat >= -40), "Southern <40S": lat < -40}
for name in os.environ.get("TESTS", "test3_u01200_1981 test2_u00900_1981").split():
    X = np.stack([torch.load(f, weights_only=False)["monthly"][:12, :2].numpy() for f in sorted(glob.glob(R + name + "/member_*.pt")) if keep(f)])
    X = np.nan_to_num(X.mean(0))
    d = (X - acc) / std                                                   # (12, 2, N) departure, std units
    print(f"\n######## {name}")
    for v, col in enumerate(["heat column", "salt column"]):
        print(f"  == {col}")
        for mo in (2, 5, 10):
            x = d[mo, v]; ax = np.abs(x)
            q = np.percentile(ax, [50, 90, 99, 99.9])
            big = ax > 5
            print(f"   month {mo + 1:2d}: |dep| median {q[0]:.2f} p90 {q[1]:.2f} p99 {q[2]:.1f} p99.9 {q[3]:.1f} max {ax.max():.0f} | "
                  f"cells >5: {big.sum()} (+{(x[big] > 0).mean():.0%}), >20: {(ax > 20).sum()}, >50: {(ax > 50).sum()} | "
                  f"area-mean dep {(x * a).sum():+.2f}, area frac positive {(a * (x > 0)).sum():.0%}, "
                  f"global drift {(((X[mo, v] - acc[mo, v]) * grid.area).sum() / (acc[mo, v] * grid.area).sum()):+.2e} of total")
        x = d[10, v]
        print("   month 11 regional area-mean dep (std units) and frac of area positive: "
              + "  ".join(f"{r} {(x[s] * a[s]).sum() / a[s].sum():+.2f} ({(a[s] * (x[s] > 0)).sum() / a[s].sum():.0%})" for r, s in regions.items()))
        top = np.argsort(-np.abs(x))[:15]
        print("   month 11 top 15 cells (lat,lon: dep): " + "  ".join(f"{lat[i]:.0f},{lon[i]:.0f}:{x[i]:+.0f}" for i in top))
        ex = np.abs(x) * a
        print(f"   share of the area-weighted |dep| in the worst 100 cells: {np.sort(ex)[::-1][:100].sum() / ex.sum():.1%}, "
              f"worst 1000: {np.sort(ex)[::-1][:1000].sum() / ex.sum():.1%}")
