"""Global ocean heat content (J, physical: the emulator's z with ACCESS-OM2's mean and std added back), 1981:
the growth pilot's 64 free-run members against ACCESS-OM2."""
import sys
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUN = Path(sys.argv[1]); OUT = Path(sys.argv[2]); DAYS = int(sys.argv[3]) if len(sys.argv) > 3 else 365
LABEL = sys.argv[4] if len(sys.argv) > 4 else "growth pilot free run"
OM2 = Path("/scratch/pawsey0364/txs156/OM2-emulator/native/freerun/accessom2_1981_2005/accessom2.pt")
om2 = torch.load(OM2, weights_only=False)
members = [torch.load(f, weights_only=False) for f in sorted(RUN.glob("member_*.pt"))]
assert all(m["first_day"] == om2["first_day"] for m in members)
truth = om2["daily"][:DAYS, 0].numpy()
ens = np.stack([m["daily"][:DAYS, 0].numpy() for m in members])
t = (np.datetime64("1981-01-01") + np.arange(DAYS)).astype("datetime64[D]").astype(object)   # python dates: no epoch mix-up
ref = truth[0]
scale = 1e22
BLUE, INK, GRID = "#2f6fd0", "#2b2b2b", "#d9d9d9"
fig, axes = plt.subplots(2, 1, figsize=(9, 6.4), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
ax = axes[0]
ax.fill_between(t, (ens.min(0) - ref) / scale, (ens.max(0) - ref) / scale, color=BLUE, alpha=0.25, lw=0, label="Emulator, 64-member range")
ax.plot(t, (ens.mean(0) - ref) / scale, color=BLUE, lw=2, label="Emulator, ensemble mean")
ax.plot(t, (truth - ref) / scale, color=INK, lw=2, ls="--", label="ACCESS-OM2")
ax.set_ylabel("OHC change since 1 Jan 1981 (10²² J)")
ax.set_title(f"Global ocean heat content, {str(t[0].year)}" + (f"–{str(t[-1].year)}" if DAYS > 366 else "") + f" ({LABEL})", loc="left", fontsize=11)
ax.legend(frameon=False, loc="upper left")
ax = axes[1]
diff = (ens - truth[None]) / scale
ax.fill_between(t, diff.min(0), diff.max(0), color=BLUE, alpha=0.25, lw=0)
ax.plot(t, diff.mean(0), color=BLUE, lw=2)
ax.axhline(0, color=INK, lw=1)
ax.set_ylabel("Emulator − ACCESS-OM2\n(10²² J)")
for a in axes:
    a.grid(axis="y", color=GRID, lw=0.6); a.spines[["top", "right"]].set_visible(False)
import matplotlib.dates as mdates
import matplotlib.ticker
axes[1].set_xlim(t[0], t[-1])
if DAYS <= 366:
    axes[1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=range(1, 13, 2)))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
else:
    axes[1].xaxis.set_major_locator(mdates.YearLocator())
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[1].xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    axes[0].xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
fig.tight_layout()
fig.savefig(OUT, dpi=150)
d = (ens.mean(0) - truth)
print(f"OHC {truth[0]:.4e} J; ACCESS-OM2 change over the period {(truth[-1]-truth[0])/scale:+.2f}e22 J, seasonal range {(truth.max()-truth.min())/scale:.2f}e22 J")
print(f"emulator mean change {(ens.mean(0)[-1]-ens.mean(0)[0])/scale:+.2f}e22 J; final error {d[-1]/scale:+.3f}e22 J; max |error| {np.abs(d).max()/scale:.3f}e22 J; "
      f"rms error {np.sqrt((d**2).mean())/scale:.3f}e22 J; member spread at end {ens[:, -1].std()/scale:.4f}e22 J")
