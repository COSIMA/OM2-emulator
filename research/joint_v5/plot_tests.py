import re, numpy as np, torch, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = "/scratch/pawsey0364/txs156/OM2-emulator/"; F = R + "research/joint/figs/"
def maps(mon, label):
    D = torch.load(f"push_fields_{mon}.pt", weights_only=False); wet = D["wet"][5].numpy() > 0; al = D["ACCESS"][5].numpy()
    names = [("ACCESS", "ACCESS"), ("epoch 22", "Emulator, epoch 22"), ("global", "Corrected: global loss"), ("half-width", "Corrected: half-width wavelet"), ("six-scale", "Corrected: six-scale wavelet")]
    fine = lambda f: f - 0.25 * (np.roll(f, 1, 0) + 2 * f + np.roll(f, -1, 0)); ok = wet & np.roll(wet, 1, 0) & np.roll(wet, -1, 0); ok[[0, -1]] = False
    boxes = [("Arctic and northern seas", slice(230, 300), slice(0, 360)), ("North Atlantic", slice(195, 260), slice(215, 290))]
    fig, ax = plt.subplots(5, 2, figsize=(13, 15), gridspec_kw=dict(width_ratios=[2.6, 1]), constrained_layout=True)
    v = np.percentile(np.abs(al[wet]), 99)
    for r, (k, nm) in enumerate(names):
        f = D[k][5].numpy(); x = (fine(f)[ok] ** 2).sum() / (fine(al)[ok] ** 2).sum()
        for c, (bn, jj, ii) in enumerate(boxes):
            a = ax[r, c]; a.set_facecolor("0.75"); im = a.pcolormesh(np.arange(360)[ii], np.arange(300)[jj], np.ma.masked_where(~wet, f)[jj, ii], cmap="RdBu_r", vmin=-v, vmax=v, rasterized=True)
            a.set_title(f"{nm}: {bn}" + (f"  (2-3 cell noise, whole ocean: {x:.1f} x ACCESS)" if c == 0 and r else ""), fontsize=10, loc="left"); a.set_ylabel("grid row j"); a.tick_params(labelsize=8)
            if r == 4: a.set_xlabel("grid column i")
    fig.colorbar(im, ax=ax, shrink=0.4, label="v, training units (normalised)", extend="both")
    fig.suptitle(f"v, mean of {label}: each spectral loss alone, 100 equal-sized corrections to a fixed field (not a trained network)", fontsize=12)
    fig.savefig(F + f"wavelet_correction_{mon}.png", dpi=130); plt.close(fig)
def noise():
    runs = [("Epoch 26", "0.35", "o", {"Feb": "v5_judge_55156466_0", "Jul": "v5_judge_55156466_1"}), ("A: weight 8", "#2a78d6", "s", {"Feb": "v5_judge_55149146_0", "Jul": "v5_judge_55149146_1"}), ("B: by region", "#d95926", "^", {"Feb": "v5_judge_55149147_0", "Jul": "v5_judge_55149147_1"})]
    fig, ax = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True, sharex=True)
    for r, s in enumerate(("Feb", "Jul")):
        for nm, col, mk, fs in runs:
            if s not in fs: continue
            T = open(R + f"native/logs/{fs[s]}.log").read(); jd = re.search(r"^JUDGE.*CRPS only, ocean / ice: (.*)$", T, re.M).group(1)
            dj = [(int(a), float(b)) for a, b in re.findall(r"day (\d+): ([\d.]+) /", jd)]; ck = {}
            for d, t in re.findall(r"^CHECK epoch \d+ day (\d+): (.*)$", T, re.M):
                q = [z for z in t.split(";") if "along j, all" in z][0]; ck[int(d)] = [float(re.search(rf"\b{k} ([\d.]+)", q.split("all:")[1]).group(1)) for k in ("v", "SST")]
            ax[r, 0].plot(*zip(*dj), color=col, marker=mk, label=nm)
            for c in (0, 1): ax[r, c + 1].plot(list(ck), [z[c] for z in ck.values()], color=col, marker=mk, label=nm)
        for c, t in enumerate(("Ocean CRPS (lower is better)", "Fine noise in v, along j", "Fine noise in SST, along j")):
            a = ax[r, c]; a.set_title(f"{t}, start {dict(Feb='1 Feb', Jul='1 Jul')[s]} 2005", fontsize=10, loc="left"); a.grid(alpha=0.25); a.spines[["top", "right"]].set_visible(False)
            if c: a.set_yscale("log"); a.axhline(1, color="k", lw=0.8, ls=":"); a.set_ylabel("x ACCESS (log; dotted = ACCESS)"); a.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g")); a.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); a.set_yticks([1, 2, 5, 10, 20])
            if r: a.set_xlabel("days into the free run")
    ax[0, 0].legend(frameon=False)
    fig.suptitle("Two-month free runs. A and B each had 5 more training epochs than epoch 26", fontsize=12); fig.savefig(F + "tests_ab_two_months.png", dpi=130); plt.close(fig)
import sys
if sys.argv[1] == "noise": noise()
else: maps("2005-02", "February 2005"); maps("2005-03", "March 2005")
