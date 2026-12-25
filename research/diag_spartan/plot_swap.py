"""Forcing-swap test figure: emulator free run from ACCESS-OM2's 2005-01-01 state with 2005-2010 forcing (blue) against
ACCESS-OM2 itself (grey), six global series. python plot_swap.py LOG OUT.png TITLE"""
import os, re, sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
log, out, title = sys.argv[1], sys.argv[2], sys.argv[3]
T = np.load(os.environ.get("DIAG_DIR", ".") + "/truth_series_2005_2010.npz")
o, ic = {}, {}
for l in open(log):
    m = re.match(r"OCN day (\d+): eta (\S+) SST (\S+) SSS (\S+) heat \S+ Tcol (\S+)", l)
    if m: o[int(m[1])] = [float(x) for x in m.groups()[1:]]
    m = re.match(r"ICE day (\d+) date \S+: N vol (\S+) ext \S+ area \S+ S vol (\S+)", l)
    if m: ic[int(m[1])] = [float(x) for x in m.groups()[1:]]
d = np.array(sorted(set(o) & set(ic))); a = np.array([o[k] + ic[k] for k in d]); yr = 2005 + (d - 1) / 365.25
panels = [("Arctic ice volume (1000 km³)", 4, "nvol"), ("Antarctic ice volume (1000 km³)", 5, "svol"), ("Mean sea level (m)", 0, "eta"),
          ("Mean surface salinity (psu)", 2, "sss"), ("Mean surface temperature (°C)", 1, "sst"), ("Full-depth mean temperature (°C)", 3, "tcol")]
fig, ax = plt.subplots(2, 3, figsize=(13, 6.5), constrained_layout=True)
for p, (name, k, key) in zip(ax.ravel(), panels):
    r = np.asarray(T[key], dtype=float); ry = 2005 + np.arange(len(r)) / 365.25
    p.plot(ry, r, color="#8a8a8a", lw=1.5, label="ACCESS-OM2")
    p.plot(yr, a[:, k], color="#257de0", lw=1.5, label="emulator")
    p.set_title(name, fontsize=10, loc="left"); p.grid(color="#e6e6e6", lw=0.6); p.set_xlim(2005, 2011)
    for s in ("top", "right"): p.spines[s].set_visible(False)
ax[0, 0].legend(frameon=False, fontsize=9)
fig.suptitle(title, fontsize=11, x=0.01, ha="left")
fig.savefig(out, dpi=130)
