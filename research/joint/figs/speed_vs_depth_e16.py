"""surface current speed against bottom depth on the last day before each epoch 16 free run blows up, ACCESS-OM2 and emulator on the same cell corners"""
import numpy as np, torch, netCDF4, matplotlib, datetime
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = "/scratch/pawsey0364/txs156/OM2-emulator/"
cells = np.flatnonzero(np.load(R + "research/joint_v5/vbound/tmask.npy").ravel())
wet = torch.load(R + "research/joint_v5/vbound/velocity_stats_u.pt", weights_only=False)["umask"].numpy().astype(bool)
with netCDF4.Dataset(R + "rerun_step/output000/ocean/ocean_grid.nc") as g:
    print([k for k in g.variables if k.startswith("h")]); hn = "hu" if "hu" in g.variables else "ht"
    h = np.ma.filled(g[hn][:], 0).astype(float).ravel()[cells]; lat = np.ma.filled(g["geolat_t"][:], np.nan).ravel()[cells]
D = torch.load(R + "native/ugrid/trainu_2005.pt", weights_only=False, mmap=True)["daily"]
ok = wet & (h > 0); arc = lat > 65; edges = np.geomspace(10, 6000, 13); mid = np.sqrt(edges[1:] * edges[:-1])
fig, axs = plt.subplots(2, 2, figsize=(11, 8.4), sharex=True, sharey=True, facecolor="white")
for r, (n, nm) in enumerate((("wavelet", "New loss"), ("oldloss", "Old loss"))):
    d = [x for x in torch.load(R + f"native/joint_v6_{n}_free_016/diag_test.pt", weights_only=False) if np.isfinite(x["oc"].numpy()).all()][-1]
    t = datetime.date(2005, 2, 1) + datetime.timedelta(days=int(d["day"]) - 1); a = D[(t - datetime.date(2005, 1, 1)).days].numpy(); e = d["oc"].numpy()
    for k, (x, lab) in enumerate(((a, "ACCESS-OM2"), (e, f"Emulator, {nm.lower()}"))):
        s = np.hypot(x[4], x[5]); ax = axs[r, k]
        for m, col, l in ((ok & ~arc, "#9aa3ad", "South of 65°N"), (ok & arc, "#d1495b", "Arctic (north of 65°N)")):
            ax.scatter(h[m], np.maximum(s[m], 2e-3), s=3, c=col, lw=0, alpha=.45, label=l, rasterized=True)
        b = np.digitize(h, edges) - 1; p = np.array([np.percentile(s[ok & (b == q)], (50, 99)) if (ok & (b == q)).sum() > 20 else (np.nan, np.nan) for q in range(12)])
        ax.plot(mid, p[:, 0], color="#111", lw=2, label="Median"); ax.plot(mid, p[:, 1], color="#111", lw=1.6, ls="--", label="99th percentile")
        ax.set(xscale="log", yscale="log", xlim=(9, 7000), ylim=(2e-3, 40)); ax.grid(color="#e6e6e3", lw=.6); ax.set_axisbelow(True)
        for q in ("top", "right"): ax.spines[q].set_visible(False)
        ax.set_title(f"{lab}: day {d['day']} ({t:%-d %B %Y}), max {s[ok].max():.1f} m/s", loc="left", fontsize=10.5)
        print(nm, lab, "corr(log)", round(np.corrcoef(np.log(h[ok]), np.log(s[ok] + 1e-4))[0, 1], 2))
        for lo, hi in ((0, 20), (20, 50), (50, 200), (200, 1000), (1000, 9999)):
            for z, zn in ((ok, "all"), (ok & arc, "Arctic"), (ok & ~arc, "rest")):
                m = z & (h > lo) & (h <= hi); print(f"   {lo}-{hi} m {zn:6s} n {m.sum():5d} mean {s[m].mean():.3f} p99 {np.percentile(s[m], 99):.2f} max {s[m].max():.2f} >1.7 m/s {(s[m] > 1.7).sum()}")
    axs[r, 0].set_ylabel("Surface current speed (m/s)")
for ax in axs[1]: ax.set_xticks([10, 100, 1000, 5000]); ax.set_xticklabels(["10", "100", "1,000", "5,000"]); ax.set_xlabel("Bottom depth (m)")
for ax in axs[:, 0]: ax.set_yticks([.01, .1, 1, 10]); ax.set_yticklabels(["0.01", "0.1", "1", "10"])
axs[0, 0].legend(loc="upper right", fontsize=8.5, frameon=False, markerscale=4)
fig.suptitle("Surface current speed against bottom depth, last day before each blow-up (epoch 16)", x=.07, ha="left", fontsize=13)
fig.tight_layout(rect=(0, 0, 1, .97)); fig.savefig("speed_vs_depth_e16.png", dpi=130)
