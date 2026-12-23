"""column heat (OHC) error, emulator minus ACCESS-OM2, on each version's final day of its CPU free run (the day before a
blow-up, else day 3660): one panel per run, a shared diverging scale; native/cpu_free/<run>/final.pt -> ohc_error_all.png"""
import os, sys, glob, numpy as np, torch, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = "/scratch/pawsey0364/txs156/OM2-emulator/"; tm = np.flatnonzero(np.load(R + "research/joint_v9/vbound/tmask.npy").ravel())
H, W = np.load(R + "research/joint_v9/vbound/tmask.npy").shape
order = ["joint_u3", "joint_v4", "joint_v5", "joint_v6_oldloss", "joint_v6_wavelet", "joint_v7_large", "joint_v7_without",
         "joint_v8_large", "joint_v8_without", "joint_v9_pool", "joint_v9_nopool"]
label = {"joint_u3": "v3", "joint_v4": "v4", "joint_v5": "v5", "joint_v6_oldloss": "v6 old loss", "joint_v6_wavelet": "v6 wavelet",
         "joint_v7_large": "v7 large-error", "joint_v7_without": "v7 without", "joint_v8_large": "v8 large-error",
         "joint_v8_without": "v8 without", "joint_v9_pool": "v9 pool", "joint_v9_nopool": "v9 no pool"}
runs = [(n, torch.load(R + f"native/cpu_free/{n}/final.pt", weights_only=False)) for n in order if os.path.exists(R + f"native/cpu_free/{n}/final.pt")]
fig, axs = plt.subplots(4, 3, figsize=(15, 15), constrained_layout=True)
lim = 1.0      # GJ/m2 (about 25 C over a 10 m column, 0.25 C over 1 km)
for ax in axs.flat:
    ax.set_axis_off()
for ax, (n, f) in zip(axs.flat, runs):
    e = np.full(H * W, np.nan); e[tm] = (f["emulator"][0] - f["access"][0]).numpy() * 1e-9
    ax.set_axis_on(); im = ax.imshow(e.reshape(H, W), origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
    rms = np.sqrt(np.nanmean(e[tm] ** 2)); bias = np.nanmean(e[tm])
    ax.set_title(f"{label[n]} (epoch {f['epoch']}): day {f['day']}, {f['date']}\n{f['how']}; RMS {rms:.2f}, mean {bias:+.2f} GJ/m²", fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
fig.colorbar(im, ax=axs, shrink=0.5, label="column heat, emulator − ACCESS-OM2 (GJ/m²)", extend="both")
fig.suptitle("Column heat error on each version's final free-run day (test from 2005-02-01, CPU, best weights)", fontsize=13)
out = R + "native/cpu_free/ohc_error_all.png"; fig.savefig(out, dpi=110); print(out, len(runs), "runs")
