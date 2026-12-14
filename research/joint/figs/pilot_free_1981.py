"""Pilot (joint_pilot) 1981 free run: daily ice area, volume (emulator vs CICE), column-heat drift vs ACCESS-OM2;
validation errors per epoch."""
import torch, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
P = "/scratch/pawsey0364/txs156/OM2-emulator/native/joint_pilot"
d = np.array(torch.load(f"{P}/free_run_1981.pt", weights_only=False), dtype=float)
day = d[:, 0]
N, S, INK, MUTED = "#2a6fdb", "#d1662b", "#222222", "#8a8a8a"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6})
fig, ax = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
months = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30]) + 1
for a in ax.flat[:3]:
    a.set_xticks(months, list("JFMAMJJASOND")); a.set_xlim(1, 365)
def pair(a, emu, ref, c, lab):
    a.plot(day, emu, color=c, lw=2, label=f"{lab} emulator")
    a.plot(day, ref, color=c, lw=1.5, ls="--", label=f"{lab} CICE")
pair(ax[0, 0], d[:, 1], d[:, 3], N, "Arctic"); pair(ax[0, 0], d[:, 2], d[:, 4], S, "Antarctic")
ax[0, 0].set_title("Sea-ice area (M km²)", loc="left", color=INK); ax[0, 0].legend(frameon=False, fontsize=8, ncol=2)
pair(ax[0, 1], d[:, 5], d[:, 7], N, "Arctic"); pair(ax[0, 1], d[:, 6], d[:, 8], S, "Antarctic")
ax[0, 1].set_title("Sea-ice volume (10³ km³)", loc="left", color=INK); ax[0, 1].legend(frameon=False, fontsize=8, ncol=2)
for i, (lab, c, ls) in enumerate((("Global", INK, "-"), ("Ross", N, "-"), ("Weddell", S, "-"))):
    ax[1, 0].plot(day, d[:, 9 + i], color=c, lw=2, ls=ls, label=lab)
ax[1, 0].axhline(0, color=MUTED, lw=0.8)
ax[1, 0].set_title("Column heat, emulator − ACCESS-OM2 (GJ/m²)", loc="left", color=INK); ax[1, 0].legend(frameon=False, fontsize=8)
e = pd.read_csv(f"{P}/epochs.csv")
for col, c, lab in (("valid_ocean_d1", N, "ocean day 1"), ("valid_ocean_d10", N, "ocean day 10"), ("valid_ocean_d40", N, "ocean day 40"),
                    ("valid_ice_d1", S, "ice day 1"), ("valid_ice_d10", S, "ice day 10"), ("valid_ice_d40", S, "ice day 40")):
    ls = {"1": ":", "10": "--", "40": "-"}[col.split("_d")[1]]
    ax[1, 1].plot(e.epoch, e[col], color=c, ls=ls, lw=1.8, label=lab)
ax[1, 1].set_xlabel("epoch"); ax[1, 1].set_title("1981 validation error (normalised rms)", loc="left", color=INK)
ax[1, 1].legend(frameon=False, fontsize=8, ncol=2)
fig.suptitle("Joint pilot (trained 1970–80, old coupler): free run from 1 Jan 1981", x=0.01, ha="left", color=INK)
fig.savefig("/scratch/pawsey0364/txs156/OM2-emulator/research/joint/figs/pilot_free_1981.png", dpi=150)
print("ok")
