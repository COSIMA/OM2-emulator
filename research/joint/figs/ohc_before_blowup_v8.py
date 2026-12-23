"""python ohc_before_blowup_v8.py RUN LABEL TITLE: a free run: the last finite day before the blow-up against ACCESS-OM2's same day: column heat content and current speed"""
import sys, numpy as np, torch, netCDF4, matplotlib, datetime
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
R = "/scratch/pawsey0364/txs156/OM2-emulator/"; run, lab, name = sys.argv[1:4]; D = R + f"native/{run}/"
cells = np.flatnonzero(np.load(R + "research/joint_v5/vbound/tmask.npy").ravel())
with netCDF4.Dataset(R + "rerun_step/output000/ocean/ocean_grid.nc") as g: lon, lat = (np.ma.filled(g[k][:], np.nan).astype(float).ravel()[cells] for k in ("geolon_t", "geolat_t"))
area = torch.load(R + "research/joint_v5/vbound/cice_areas.pt", map_location="cpu", weights_only=False)["tarea"].double().numpy().ravel(); area = area if area.size == cells.size else area[cells]
w = lambda v: float(np.nansum(v * area) / (area * np.isfinite(v)).sum())
wet = torch.load(R + "research/joint_v5/vbound/velocity_stats_u.pt", map_location="cpu", weights_only=False)["umask"].numpy().astype(bool)   # velocities sit on cell corners: where a corner touches land there is none (shown as land)
diag = torch.load(D + f"diag_{lab}.pt", map_location="cpu", weights_only=False); good = [d for d in diag if np.isfinite(d["oc"].numpy()).all()][-1]; e = good["oc"].double().numpy(); n = good["day"]
rows = torch.load(D + f"free_{lab}.pt", map_location="cpu", weights_only=False)["rows"]; Y = lambda y: torch.load(R + f"native/ugrid/trainu_{y}.pt", map_location="cpu", weights_only=False, mmap=True)["daily"]
start = datetime.date(2005, 2, 1) if lab == "test" else datetime.date(1990, 5, 1); best = []
for off in (-1,):   # day 1 is 1 February          # which calendar day the run's day n is: the emulator's and ACCESS's own logged global heat settle it
    t = start + datetime.timedelta(days=(int(n) + off) % (365 if lab == "control" else 10 ** 6)); a = Y(t.year)[(t - datetime.date(t.year, 1, 1)).days].double().numpy(); best.append((abs(w(a[0]) / 1e9 - rows[int(n) - 1].get("heat_access", {"global": w(a[0]) / 1e9})["global"]), off, t, a))
    print("offset", off, t, "ACCESS heat", w(a[0]) / 1e9, "logged rows[n-1]", rows[int(n) - 1].get("heat_access", {"global": w(a[0]) / 1e9})["global"], "rows[n-2]", rows[int(n) - 2].get("heat_access", {"global": 0})["global"])
miss, off, t, a = min(best, key=lambda q: q[0]); print("day", n, "->", t, "misfit", miss, "emulator", w(e[0]) / 1e9, "logged", rows[int(n) - 1]["heat"]["global"])
seq = LinearSegmentedColormap.from_list("s", ["#eef4fb", "#9cc3ea", "#3f86cf", "#174a86", "#08244a"]); div = LinearSegmentedColormap.from_list("d", ["#0b3c7a", "#4c8fd0", "#b5d0ea", "#eeeeec", "#f2c0a8", "#d9694a", "#8c1c13"])
fig = plt.figure(figsize=(15, 8.2), facecolor="white"); gs = fig.add_gridspec(2, 3, hspace=.42, wspace=.06)
def panel(pos, v, cmap, lo, hi, title):
    ax = fig.add_subplot(pos); ok = np.isfinite(v); im = ax.scatter(((lon - 20) % 360 + 20)[ok], lat[ok], c=v[ok], s=1.6, marker="s", lw=0, cmap=cmap, vmin=lo, vmax=hi, rasterized=True)
    ax.set(xlim=(20, 380), ylim=(-80, 90)); ax.set_xticks([60, 120, 180, 240, 300, 360]); ax.set_xticklabels(["60E", "120E", "180", "120W", "60W", "0"], fontsize=8); ax.set_yticks([-60, -30, 0, 30, 60]); ax.tick_params(labelsize=8, color="#999")
    if pos.colspan.start: ax.set_yticklabels([])
    ax.set_facecolor("#d9d9d6"); ax.set_title(title, fontsize=11, loc="left", color="#222"); return ax, im
sp = [np.where(wet, np.hypot(x[4], x[5]), np.nan) for x in (a, e)]
for r, (A, E_, lo, hi, dl, nm, unit) in enumerate(((a[0] / 1e9, e[0] / 1e9, -20, 110, 6, "column heat", "GJ/m²"), (sp[0], sp[1], 0, 1, 1, "surface current speed", "m/s"))):
    df = E_ - A; stat = (lambda v: f"mean {w(v):.1f}") if r == 0 else (lambda v: f"max {np.nanmax(v):.1f}"); print(nm, "ACCESS", w(A), np.nanmax(A), "emulator", w(E_), np.nanmax(E_), "diff", w(df), "rms", w(df ** 2) ** .5, "cells > 1 m/s" if r else "", (E_ > 1).sum() if r else "", (A > 1).sum() if r else "")
    a1, i1 = panel(gs[r, 0], A, seq, lo, hi, f"ACCESS-OM2, {nm} ({stat(A)})"); a2, _ = panel(gs[r, 1], E_, seq, lo, hi, f"Emulator ({stat(E_)})"); a3, i2 = panel(gs[r, 2], df, div, -dl, dl, f"Emulator − ACCESS-OM2 (rms {w(df ** 2) ** .5:.2g})")
    for im, axs, asp in ((i1, [a1, a2], 50), (i2, a3, 25)):
        cb = fig.colorbar(im, ax=axs, orientation="horizontal", fraction=.05, pad=.12, aspect=asp, extend="both" if r == 0 or im is i2 else "max"); cb.set_label(unit, fontsize=9); cb.ax.tick_params(labelsize=8); cb.outline.set_visible(False)
fig.suptitle(f"{name}: day {n} of the {lab} free run ({t:%-d %B %Y}" + (" forcing" if lab == "control" else "") + "), the last day before it blows up", x=.125, y=.96, ha="left", fontsize=13)
fig.savefig(f"ohc_before_blowup_{run}_{lab}.png", dpi=130, bbox_inches="tight")
