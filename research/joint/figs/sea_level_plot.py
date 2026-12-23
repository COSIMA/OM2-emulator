"""Plot sea_level.py's sea_level_mm.csv -> sea_level.png. usage: python sea_level_plot.py OUT_DIR"""
import sys, csv, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
o = sys.argv[1]; rows = list(csv.DictReader(open(f"{o}/sea_level_mm.csv")))
t = np.array([int(r["month"][:4]) + (int(r["month"][5:]) - 0.5) / 12 for r in rows]); g = lambda k: np.array([float(r[k]) for r in rows])
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True, sharey=True)
for a, k, title in ((ax[0], "gmsl", "GMSL (model volume + steric)"), (ax[1], "steric", "Global-mean steric sea level")):
    e = [g(f"{k}_emu_{c}") for c in ("uniform", "top700", "below700")]
    a.fill_between(t, np.min(e, 0), np.max(e, 0), color="#eb6834", alpha=0.2, lw=0, label="Emulator: range over assumed depth of heat error")
    a.plot(t, e[0], color="#eb6834", lw=2, label="Emulator: heat error spread evenly with depth")
    a.plot(t, g(f"{k}_access"), color="#2a78d6", lw=2, label="ACCESS-OM2")
    a.set_xticks(range(2005, 2013), [str(y) for y in range(2005, 2013)]); a.set_title(title); a.grid(alpha=0.25, lw=0.6); a.axhline(0, color="#888", lw=0.6)
ax[0].set_ylabel("mm, relative to Feb 2005"); ax[1].legend(frameon=False, loc="upper left")
fig.suptitle("joint_bias_vb free run, monthly means, Feb 2005 – Mar 2012")
fig.savefig(f"{o}/sea_level.png", dpi=150)
