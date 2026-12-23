"""surface current speed against bottom depth on day 40 of epoch 16's last training windows (16 start dates), ACCESS-OM2 and both losses on the same cell corners"""
import glob, re, numpy as np, torch, netCDF4, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = "/scratch/pawsey0364/txs156/OM2-emulator/"
cells = np.flatnonzero(np.load(R + "research/joint_v5/vbound/tmask.npy").ravel()); wet = torch.load(R + "research/joint_v5/vbound/velocity_stats_u.pt", weights_only=False)["umask"].numpy().astype(bool)
with netCDF4.Dataset(R + "rerun_step/output000/ocean/ocean_grid.nc") as g: h = np.ma.filled(g["hu"][:], 0).astype(float).ravel()[cells]; lat = np.ma.filled(g["geolat_t"][:], np.nan).ravel()[cells]
ok = wet & (h > 0); arc = lat > 65; edges = np.geomspace(10, 6000, 13); mid = np.sqrt(edges[1:] * edges[:-1])
S = {}
for n in ("wavelet", "oldloss"):
    for f in glob.glob(R + f"native/joint_v6_{n}_windows_016/diag_win*.pt"):
        a = int(re.search(r"win(\d+)", f)[1]); d = torch.load(f, weights_only=False)[-1]; x = d["oc"].numpy(); S.setdefault(a, {})[n] = np.hypot(x[4], x[5]) if d["day"] == 40 and np.isfinite(x).all() else None
for a in S:
    t = np.datetime64("1970-01-01") + np.timedelta64(a + 39, "D"); y = str(t)[:4]; i = int((t - np.datetime64(y + "-01-01")).astype(int))
    x = torch.load(R + f"native/ugrid/trainu_{y}.pt", weights_only=False, mmap=True)["daily"][i].numpy(); S[a]["access"] = np.hypot(x[4], x[5]); print("window", a, "day 40 =", t, {k: None if v is None else round(float(v[ok].max()), 2) for k, v in S[a].items()})
use = [a for a in S if all(S[a].get(k) is not None for k in ("wavelet", "oldloss", "access"))]; print("windows used", len(use), "of", len(S)); H, A = np.tile(h[ok], len(use)), np.tile(arc[ok], len(use))
fig, axs = plt.subplots(1, 3, figsize=(15, 5), sharex=True, sharey=True, facecolor="white")
for ax, (k, nm) in zip(axs, (("access", "ACCESS-OM2"), ("wavelet", "Emulator, new loss"), ("oldloss", "Emulator, old loss"))):
    s = np.concatenate([S[a][k][ok] for a in use])
    for m, c, l in ((~A, "#9aa3ad", "South of 65°N"), (A, "#d1495b", "Arctic (north of 65°N)")): ax.scatter(H[m], np.maximum(s[m], 2e-3), s=2, c=c, lw=0, alpha=.3, label=l, rasterized=True)
    b = np.digitize(H, edges) - 1; p = np.array([np.percentile(s[b == q], (50, 99)) if (b == q).sum() > 20 else (np.nan, np.nan) for q in range(12)])
    ax.plot(mid, p[:, 0], color="#111", lw=2, label="Median"); ax.plot(mid, p[:, 1], color="#111", lw=1.6, ls="--", label="99th percentile")
    ax.set(xscale="log", yscale="log", xlim=(9, 7000), ylim=(2e-3, 40), xlabel="Bottom depth (m)"); ax.grid(color="#e6e6e3", lw=.6); ax.set_axisbelow(True); ax.set_title(f"{nm}, max {s.max():.1f} m/s", loc="left", fontsize=10.5)
    for q in ("top", "right"): ax.spines[q].set_visible(False)
    for lo, hi in ((0, 20), (20, 50), (50, 200), (200, 1000), (1000, 9999)):
        for z, zn in ((A, "Arctic"), (~A, "rest")):
            m = z & (H > lo) & (H <= hi); print(f"{nm:20s} {lo}-{hi} m {zn:6s} n {m.sum():7d} mean {s[m].mean():.3f} p99 {np.percentile(s[m], 99):.2f} max {s[m].max():.2f} >1.7: {(s[m] > 1.7).sum()}")
axs[0].set_ylabel("Surface current speed (m/s)"); axs[0].set_yticks([.01, .1, 1, 10]); axs[0].set_yticklabels(["0.01", "0.1", "1", "10"]); axs[0].set_xticks([10, 100, 1000, 5000]); axs[0].set_xticklabels(["10", "100", "1,000", "5,000"]); axs[0].legend(loc="upper right", fontsize=8.5, frameon=False, markerscale=5)
fig.suptitle(f"Surface current speed against bottom depth: day 40 of {len(use)} training windows (epoch 16)", x=.04, ha="left", fontsize=13); fig.tight_layout(rect=(0, 0, 1, .97)); fig.savefig("speed_vs_depth_day40.png", dpi=130)
