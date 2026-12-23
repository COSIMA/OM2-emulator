"""The smoke test's pool on the date x age plane, replayed from the training's seeded generators (8 GPUs x 8 runs)."""
import sys, numpy as np, torch, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
TRAIN, WINDOW, B, BATCHES, R, STRIDE, AGE = (1970, 1975), 40, 4, 2, 8, 5, 30
first = nat.year_start_step(TRAIN[0]) // 16 + nat.MEMORY_DAYS + 1
last = (nat.year_start_step(TRAIN[1]) + nat.steps_in_year(TRAIN[1])) // 16 - WINDOW
allowed = torch.arange(first, last)
starts, entries = [], []
for rank in range(8):
    g = torch.Generator().manual_seed(7919 * (rank + 1))
    for _ in range(2 * BATCHES):                       # epochs 0-1 draw their samples from ACCESS-OM2's state
        torch.randint(len(allowed), (B,), generator=g)
    ok = allowed[allowed + AGE + WINDOW <= allowed.max()]
    start = ok[torch.randint(len(ok), (R,), generator=g)]
    for d0 in start.tolist():
        starts.append(d0)
        for j in range(AGE // STRIDE + 1):
            entries.append((d0 + j * STRIDE, j * STRIDE))
day0 = np.datetime64("1970-01-01")
dates = np.array([day0 + np.timedelta64(d, "D") for d, _ in entries]).astype("datetime64[D]")
years = 1970 + (np.array([d for d, _ in entries])) / 365.25
ages = np.array([a for _, a in entries])
fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), constrained_layout=True, gridspec_kw={"width_ratios": [3, 1]})
h = axes[0].hist2d(years, ages, bins=[np.arange(1970, 1976.01, 1 / 12), np.arange(-2.5, AGE + 5, 5)], cmap="viridis", cmin=1)
fig.colorbar(h[3], ax=axes[0], label="pool starts per month and age bin")
axes[0].set_xlabel("date of the start (year)"); axes[0].set_ylabel("age: days the run has drifted on its own")
axes[0].axvspan(1970, 1970 + nat.MEMORY_DAYS / 365.25, color="grey", alpha=0.2)
axes[0].set_title(f"Smoke test's pool on the date x age plane: 8 GPUs x {R} free runs, a start every {STRIDE} days of age (max {AGE} days)")
axes[1].hist(ages, bins=np.arange(-2.5, AGE + 5, 5), color="#1f6fb4", rwidth=0.85)
axes[1].set_xlabel("age (days)"); axes[1].set_ylabel("pool starts"); axes[1].set_title("ages in the pool")
fig.savefig("/scratch/pawsey0364/txs156/OM2-emulator/research/native_pool_smoke/pool_plane.png", dpi=110)
print(len(starts), "runs,", len(entries), "starts; first start", dates.min(), "last", dates.max())
