"""Every free run of a pool as one row: days since its start across, its global value coloured; and its difference from
ACCESS-OM2 on the same days. Usage: python pool_rows.py RUN_DIR EPOCH"""
import sys, glob, numpy as np, torch, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
run, epoch = sys.argv[1], int(sys.argv[2])
files = sorted(glob.glob(f"{run}/pools/epoch{epoch:03d}_gpu*.pt"))
parts = [torch.load(f, weights_only=False) for f in files]
own = torch.cat([p["own"] for p in parts]).numpy(); truth = torch.cat([p["truth"] for p in parts]).numpy()
start = torch.cat([p["start_day"] for p in parts]).numpy()
order = np.argsort(start); own, truth, start = own[order], truth[order], start[order]
R, A, _ = own.shape
names = ["Heat content, ocean total (J)", "Salt content, ocean total (psu kg)", "SST, global mean (°C)", "SSS, global mean (psu)",
         "Surface u, global mean (m/s)", "Surface v, global mean (m/s)"]
dates = [str(np.datetime64("1970-01-01") + np.timedelta64(int(d), "D")) for d in start]
fig, axes = plt.subplots(6, 2, figsize=(14, 4 + 3.2 * 6), constrained_layout=True)
for v in range(6):
    im = axes[v, 0].imshow(own[:, :, v], aspect="auto", cmap="viridis", interpolation="nearest", extent=(0.5, A + 0.5, R - 0.5, -0.5))
    fig.colorbar(im, ax=axes[v, 0])
    d = own[:, :, v] - truth[:, :, v]
    lim = np.nanpercentile(np.abs(d), 99) or 1
    im = axes[v, 1].imshow(d, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest", extent=(0.5, A + 0.5, R - 0.5, -0.5))
    fig.colorbar(im, ax=axes[v, 1])
    axes[v, 0].set_title(f"{names[v]}: the free run", fontsize=10)
    axes[v, 1].set_title(f"{names[v]}: free run minus ACCESS-OM2", fontsize=10)
    for ax in axes[v]:
        ax.set_ylabel("free run (sorted by start date)")
        ticks = np.linspace(0, R - 1, min(R, 8)).astype(int)
        ax.set_yticks(ticks); ax.set_yticklabels([dates[t] for t in ticks], fontsize=7)
for ax in axes[-1]:
    ax.set_xlabel("days since the run left ACCESS-OM2's state")
fig.suptitle(f"Pool of epoch {epoch}: {R} free runs, {A} days each", fontsize=13)
out = f"{run}/pools/pool_rows_epoch{epoch:03d}.png"
fig.savefig(out, dpi=300)
print(out, R, "runs")
