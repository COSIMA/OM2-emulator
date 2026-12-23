"""Ross Sea shelf budget, emulator (strict pilot) vs ACCESS-OM2: annual sums of each term, and cumulative terms, SST,
SSS, sea ice through 1981-1990.   python plot.py EMULATOR_BUDGET 'truth_19*.pt' OUT.png"""
import sys
import datetime as dt
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

em = torch.load(sys.argv[1], weights_only=False)
import glob
parts = [torch.load(f, weights_only=False) for f in sorted(glob.glob(sys.argv[2]))]          # truth_YYYY.pt, in order
tr = {"day0": parts[0]["day0"], "daily": {k: torch.cat([p["daily"][k] for p in parts]) for k in parts[0]["daily"]}}
TERMS = ["surface_rest", "surface_bulk", "prescribed", "transport"]
LABEL = {"surface_rest": "surface: sea ice & other prescribed", "surface_bulk": "surface: bulk formulae (from SST)",
         "prescribed": "prescribed (climatology)", "transport": "transport"}
COLOR = {"surface_rest": "#4C78A8", "surface_bulk": "#F58518", "prescribed": "#8C8C8C", "transport": "#54A24B"}
from common import nat
epoch = dt.date(nat.FIRST_YEAR, 1, 1)          # global day 0 (native_freerun.day_month)


def series(b):
    d = b["daily"]; day0 = b["day0"]; n = d["transport"].shape[0]
    t = np.array([epoch + dt.timedelta(days=int(day0 + i)) for i in range(n)])
    return t, d


te, de = series(em); tt, dtr = series(tr)
# align on common days
common = sorted(set(te) & set(tt)); ie = np.isin(te, common); it = np.isin(tt, common); t = np.array(common)
years = np.array([x.year for x in t])
print("annual sums over the region (heat 1e18 J, salt 1e12 kg):  emulator | ACCESS-OM2")
for v, (name, scale) in enumerate((("heat", 1e18), ("salt", 1e12))):
    print(f" {name}")
    for k in TERMS + ["transport_unlimited"]:
        if k not in de: continue
        e = de[k][ie][:, v].numpy() / scale
        o = dtr[k][it][:, v].numpy() / scale if k in dtr else None
        row = "  ".join(f"{e[years == y].sum():+7.1f}|{(o[years == y].sum() if o is not None else float('nan')):+7.1f}" for y in range(1981, 1991))
        print(f"  {k:20s} {row}")
fig, axes = plt.subplots(5, 1, figsize=(11, 15), sharex=True)
for v, (name, scale, unit) in enumerate((("heat", 1e18, "10$^{18}$ J"), ("salt", 1e12, "10$^{12}$ kg"))):
    ax = axes[v]
    for k in TERMS:
        ax.plot(t, np.cumsum(de[k][ie][:, v].numpy()) / scale, color=COLOR[k], lw=1.8, label=f"{LABEL[k]}, emulator")
        ax.plot(t, np.cumsum(dtr[k][it][:, v].numpy()) / scale, color=COLOR[k], lw=1.2, ls="--", label=f"{LABEL[k]}, ACCESS-OM2")
    tot_e = sum(np.cumsum(de[k][ie][:, v].numpy()) for k in TERMS) / scale
    tot_o = sum(np.cumsum(dtr[k][it][:, v].numpy()) for k in TERMS) / scale
    ax.plot(t, tot_e, color="k", lw=1.8, label="total change, emulator"); ax.plot(t, tot_o, color="k", lw=1.2, ls="--", label="total change, ACCESS-OM2")
    ax.set_ylabel(f"cumulative {name}\n({unit})"); ax.axhline(0, color="0.7", lw=0.6)
    ax.set_title(f"Ross Sea shelf {name} budget since {t[0]:%d %b %Y}: emulator (solid) vs ACCESS-OM2 (dashed)", loc="left", fontsize=10)
    if v == 0: ax.legend(fontsize=7, ncol=2, frameon=False, loc="lower left")
for ax, k, lab in ((axes[2], "sst", "SST (°C)"), (axes[3], "sss", "SSS (psu)"), (axes[4], "aice", "sea-ice fraction")):
    ax.plot(t, de[k][ie].numpy(), color="#4C78A8", lw=1.2, label="emulator"); ax.plot(t, dtr[k][it].numpy(), color="k", lw=1.0, ls="--", label="ACCESS-OM2")
    ax.set_ylabel(lab); ax.legend(fontsize=8, frameon=False)
ticks = [dt.date(y, 1, 1) for y in range(t[0].year, t[-1].year + 2)]
axes[-1].set_xticks(ticks); axes[-1].set_xticklabels([str(x.year) for x in ticks])
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="0.9")
fig.tight_layout(); fig.savefig(sys.argv[3], dpi=110)
print("saved", sys.argv[3])
