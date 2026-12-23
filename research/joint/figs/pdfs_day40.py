"""discrete pdfs of each ocean variable over the wet cells, day 40 of epoch 16's last training windows: ACCESS-OM2, new loss, old loss; normalised (as the network sees them, beside a Gaussian) and physical"""
import glob, os, re, sys, numpy as np, torch, netCDF4, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = "/scratch/pawsey0364/txs156/OM2-emulator/"; sys.path.insert(0, R + "research/joint_v6"); os.chdir(R + "research/joint_v6"); os.environ["MODE"] = "eval"
import full; nat = full.nat
L = lambda p, **k: torch.load(p, map_location="cpu", weights_only=False, **k)
N = nat.Normalisation(L(nat.NATIVE_CACHE / "normalisation.pt")); u = L(nat.NATIVE_CACHE / "ugrid" / "normalisation_u.pt")
N.state_mean[:, 4:6] = u["state_mean"].double(); N.state_var[:, 4:6] = u["state_var"].double(); N.state_std_floor[4:6] = u["state_std_floor"].double()
cells = np.flatnonzero(np.load("vbound/tmask.npy").ravel()); wet = L("vbound/velocity_stats_u.pt")["umask"].numpy().astype(bool); sea = np.ones(cells.size, bool)
with netCDF4.Dataset(R + "rerun_step/output000/ocean/ocean_grid.nc") as g: ht = np.ma.filled(g["ht"][:], 0).astype(float).ravel()[cells]
use = [sea] * 4 + [wet] * 2; names = ["Column heat", "Column salt", "SST", "SSS", "u", "v"]; files = {}
def access(day):
    t = np.datetime64("1970-01-01") + np.timedelta64(int(day), "D"); y = str(t)[:4]
    if y not in files: files[y] = L(R + f"native/ugrid/trainu_{y}.pt", mmap=True)["daily"]
    return files[y][int((t - np.datetime64(y + "-01-01")).astype(int))].double().numpy()
def z(x, day): m, s = N.state(torch.tensor([int(day) * nat.STEPS_PER_DAY + nat.STEPS_PER_DAY // 2 - 1])); return ((x - m[0].numpy()) / s[0].numpy())
def phys(x): return np.stack([x[0] / (1035 * 3992 * np.maximum(ht, 1)), x[1] / (1035 * np.maximum(ht, 1)), *x[2:]])
Z, P, bad = {k: [] for k in ("access", "wavelet", "oldloss")}, {k: [] for k in ("access", "wavelet", "oldloss")}, None
for f in sorted(glob.glob(R + "native/joint_v6_wavelet_windows_016/diag_win*.pt")):
    a = int(re.search(r"win(\d+)", f)[1]); d = {"wavelet": L(f), "oldloss": L(f.replace("wavelet", "oldloss"))}
    if d["wavelet"][-1]["day"] != 40:
        q = [x for x in d["wavelet"] if np.isfinite(x["oc"].numpy()).all()][-2]; bad = (q["day"], z(q["oc"].double().numpy(), a + q["day"] - 1), phys(q["oc"].double().numpy())); continue
    for k in Z:
        x = access(a + 39) if k == "access" else d[k][-1]["oc"].double().numpy(); Z[k].append(z(x, a + 39)); P[k].append(phys(x))
# ACCESS-OM2 over all its training years, every 10th day: what a cap would cut, and each cell's own range
long, lo, hi = [], None, None
for day in range(366, 12410, 10):
    q = z(access(day), day).astype("f4"); long.append(q[:, ::7]); lo = q if lo is None else np.minimum(lo, q); hi = q if hi is None else np.maximum(hi, q)
long = np.stack(long); print("ACCESS 1971-2003, z of every 10th day (tails: every 7th cell; max: all cells)")
for v in range(6):
    s = np.abs(long[:, v][:, use[v][::7]]).ravel(); m = use[v]; e = np.percentile(s, (99, 99.9, 99.99)); x = long[:, v][:, use[v][::7]].ravel(); kur = ((x - x.mean()) ** 4).mean() / x.var() ** 2
    print(f"{names[v]:12s} |z| p99 {e[0]:.1f} p99.9 {e[1]:.1f} p99.99 {e[2]:.1f} max {max(-lo[v][m].min(), hi[v][m].max()):.1f} std {x.std():.2f} kurtosis {kur:.1f} (Gaussian 3)")
    for k in ("wavelet", "oldloss"):
        y = np.stack([q[v][m] for q in Z[k]]); out = (y > hi[v][m] + 1) | (y < lo[v][m] - 1)
        print(f"      {k:8s} |z| p99 {np.percentile(abs(y), 99):.1f} p99.9 {np.percentile(abs(y), 99.9):.1f} p99.99 {np.percentile(abs(y), 99.99):.1f} max {abs(y).max():.1f} | cells a day beyond ACCESS p99.99: {(abs(y) > e[2]).sum() / len(y):.0f} | beyond the cell's own ACCESS range by 1: {out.sum() / len(y):.0f} a day, median depth {np.median(np.tile(ht[m], (len(y), 1))[out]) if out.any() else 0:.0f} m")
    y = np.stack([q[v][m] for q in Z["access"]]); print(f"      ACCESS on those days: beyond p99.99 {(abs(y) > e[2]).sum() / len(y):.0f} a day, beyond own range by 1: {((y > hi[v][m] + 1) | (y < lo[v][m] - 1)).sum() / len(y):.0f}")
    b = bad[1][v][m]; print(f"      window that blew up, day {bad[0]}: max |z| {abs(b).max():.1f}, beyond p99.99 {(abs(b) > e[2]).sum()}")
C = {"access": ("#111111", "ACCESS-OM2"), "wavelet": ("#2a78d6", "Emulator, new loss"), "oldloss": ("#eb6834", "Emulator, old loss")}
def draw(D, b, edges, xl, title, out, gauss):
    fig, axs = plt.subplots(2, 3, figsize=(14, 8), facecolor="white")
    for v, ax in enumerate(axs.ravel()):
        ed = edges[v]; c = (ed[1:] + ed[:-1]) / 2; w = np.diff(ed)
        pdf = lambda y: np.where((h := np.histogram(np.clip(y, ed[0], ed[-1]), ed)[0]) > 0, h / h.sum() / w, np.nan)
        for k in C: ax.step(c, pdf(np.concatenate([q[v][use[v]] for q in D[k]])), where="mid", color=C[k][0], lw=1.8, label=C[k][1])
        ax.step(c, pdf(b[v][use[v]]), where="mid", color="#2a78d6", lw=1, ls=":", label=f"New loss, window that blew up (day {bad[0]})")
        if gauss: ax.plot(c, np.exp(-c ** 2 / 2) / np.sqrt(2 * np.pi), color="#8a8a86", lw=1.4, ls="--", label="Gaussian")
        ax.set_yscale("log"); ax.set_ylim(1e-7 if gauss else None, 2 if gauss else None); ax.set_title(names[v] if gauss else xl[v][0], loc="left", fontsize=11); ax.set_xlabel(xl if gauss else xl[v][1]); ax.grid(color="#e6e6e3", lw=.6); ax.set_axisbelow(True)
        for q in ("top", "right"): ax.spines[q].set_visible(False)
    for ax in axs[:, 0]: ax.set_ylabel("Probability density")
    h, l = axs[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="upper left", bbox_to_anchor=(.035, .955), ncol=5, frameon=False, fontsize=9.5)
    fig.suptitle(title, x=.04, ha="left", fontsize=13); fig.tight_layout(rect=(0, 0, 1, .93)); fig.savefig(R + "research/joint/figs/" + out, dpi=120)
draw(Z, bad[1], [np.arange(-30, 30.5, .5)] * 6, "Standard deviations from the cell's seasonal normal", f"Each variable in every ocean cell, day 40 of {len(Z['access'])} training windows (end bins hold everything beyond ±30)", "pdfs_day40_normalised.png", True)
draw(P, bad[2], [np.linspace(-15, 45, 121), np.linspace(-10, 80, 121), np.linspace(-5, 40, 121), np.linspace(-10, 80, 121), np.linspace(-2.5, 2.5, 121), np.linspace(-2.5, 2.5, 121)],
     [("Column-mean temperature", "°C"), ("Column-mean salinity", "psu"), ("SST", "°C"), ("SSS", "psu"), ("u", "m/s"), ("v", "m/s")], f"Each variable in physical units, day 40 of {len(Z['access'])} training windows (end bins hold everything beyond)", "pdfs_day40_physical.png", False)
print("done")
