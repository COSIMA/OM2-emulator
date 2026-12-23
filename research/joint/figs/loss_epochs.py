"""joint_fold training: train and validation loss per epoch, ocean and ice in their own panels (different scales)."""
import csv, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
rows = list(csv.DictReader(open("/scratch/pawsey0364/txs156/OM2-emulator/native/joint_fold/epochs.csv")))
ep = [int(r["epoch"]) for r in rows]
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#cccccc", "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "font.family": "DejaVu Sans"})
fig, axes = plt.subplots(2, 1, figsize=(4.0, 3.6), dpi=200, sharex=True)
for ax, key, name in ((axes[0], "ocean", "Ocean loss"), (axes[1], "ice", "Ice loss")):
    tr = [float(r[f"train_{key}"]) for r in rows]
    va = [float(r[f"valid_{key}"]) for r in rows]
    ax.plot(ep, tr, color=BLUE, lw=1.5, label="train")
    ax.plot(ep, va, color=ORANGE, lw=1.5, label="validation (2004)")
    ax.set_title(name, loc="left", fontsize=9, color=INK)
    ax.grid(axis="y", color="#eeeeee", lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.text(ep[-1] + 1, va[-1], f"{va[-1]:.3f}", color=INK, fontsize=7, va="center")
axes[0].legend(frameon=False, fontsize=7, loc="upper right", labelcolor=INK)
axes[1].set_xlabel("epoch")
fig.suptitle("joint_fold: loss per epoch", x=0.02, ha="left", fontsize=10, color=INK)
fig.text(0.02, 0.005, "Paused after epoch 75 for free runs; epochs 76+ on 15 nodes (batch 240, not 256).",
         fontsize=6, color=MUTED)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig("joint_fold_loss.png")
