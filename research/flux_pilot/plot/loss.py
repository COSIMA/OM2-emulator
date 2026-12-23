import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
N = "/scratch/pawsey0364/txs156/OM2-emulator/native/"
def read(p):
    with open(p) as f:
        return list(csv.DictReader(f))
runs = {"Flux pilot (1 node)": (read(N + "flux_pilot/epochs.csv"), "#2a6fdb"),
        "face_run (2 nodes)": (read(N + "face_run/epochs.csv"), "#d9622b")}
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharex=True)
panels = [("train_loss", "Training loss (window mean)"), ("valid_loss", "Validation loss (40-day mean)"), ("valid_day40", "Validation loss, day 40")]
maxu = max(int(r["updates"]) for r in runs["Flux pilot (1 node)"][0])
for ax, (col, title) in zip(axes, panels):
    for name, (rows, colour) in runs.items():
        rows = [r for r in rows if int(r["updates"]) <= maxu + 60]
        u = [int(r["updates"]) for r in rows]; v = [float(r[col]) for r in rows]
        ax.plot(u, v, color=colour, lw=2, label=name)
        ax.annotate(f"{v[-1]:.3f}", (u[-1], v[-1]), xytext=(4, 0), textcoords="offset points", fontsize=8, color="#333", va="center")
        # window changes
        prev = None
        for r in rows:
            w = r["window_days"]
            if prev is not None and w != prev:
                ax.axvline(int(r["updates"]), color=colour, lw=0.8, ls=":", alpha=0.8)
            prev = w
    ax.set_title(title, fontsize=10); ax.set_xlabel("updates"); ax.grid(alpha=0.25, lw=0.5)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
axes[0].legend(frameon=False, fontsize=9)
fig.text(0.5, -0.02, "Dotted lines: switch to longer windows (5 -> 15 -> 40 days), in each run's colour. face_run averages 2x the samples per update.", ha="center", fontsize=8, color="#555")
fig.tight_layout()
fig.savefig("/scratch/pawsey0364/txs156/OM2-emulator/research/flux_pilot/plot/loss.png", dpi=150, bbox_inches="tight")
print("ok")
