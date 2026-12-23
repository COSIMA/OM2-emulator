"""energy spectra on day 510 (25 June 2006), emulator v5 epoch 22 against ACCESS-OM2, along i and along j, on the fields the loss sees"""
import numpy as np, torch
torch.Tensor.pin_memory = lambda self, *a, **k: self
import full; from full import T, nat, npl, fast; from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
npl.WEATHER_PATH = Path("/scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt"); dev = torch.device("cpu")
grid, norm, step, ice, joint, losses, mask, area = full.build(dev); cells = torch.from_numpy(np.asarray(grid.ocean_cells)).long(); H, W = 300, 360
D = T.ROOT / "native/joint_v5_free_epoch_022r"; d = [q for q in torch.load(D / "diag_test.pt", weights_only=False) if q["day"] == 510][0]
e = d["oc"].double()[:6]; a = torch.load(T.ROOT / "native/train_2006.pt", weights_only=False, mmap=True)["daily"][175].double()
mu, sd = (x[0].double() for x in norm.state(torch.tensor([full.day_of("2006-06-25") * 16 + 8])))
def g(x): z = torch.zeros(6, H * W, dtype=torch.float64); z[:, cells] = (x - mu) / sd; return z.view(6, H, W)
Z = {"ACCESS-OM2": g(a), "Emulator v5": g(e)}
def along_i(z): p = torch.fft.rfft(z, dim=-1).abs().square().mean(1) / W ** 2; return W / np.arange(1, W // 2 + 1), p[:, 1:].numpy()
def along_j(z):     # each column carried on over the fold, as spectral_loss_j
    far_t = z.flip(-2).flip(-1); far_u = -torch.cat([torch.roll(z[..., :-1, :].flip(-2).flip(-1), -1, -1), torch.zeros_like(z[..., :1, :])], -2)
    far = torch.where(torch.tensor([0, 0, 0, 0, 1, 1]).bool()[:, None, None], far_u, far_t); l = torch.cat([z, far], -2)[..., :W // 2]; n = 2 * H
    p = torch.fft.rfft(l.transpose(-1, -2), dim=-1).abs().square().mean(1) / n ** 2; return n / np.arange(1, n // 2 + 1), p[:, 1:].numpy()
def smooth(wl, p):      # mean over log-spaced bands, 12 a decade
    b = np.floor(np.log10(wl.max() / wl) * 12 + 1e-9).astype(int); u = np.unique(b); return np.array([np.exp(np.log(wl[b == k]).mean()) for k in u]), np.array([p[b == k].mean() for k in u])
V = [(0, "Column heat"), (2, "SST"), (4, "Current u"), (5, "Current v")]; col = {"ACCESS-OM2": "#3a3a38", "Emulator v5": "#2a78d6"}
fig, axs = plt.subplots(2, 4, figsize=(14.5, 7.2), sharex=True, facecolor="white"); tk = [2, 3, 4, 8, 16, 32, 64, 128]
for r, (f, lab) in enumerate(((along_i, "along i (rows)"), (along_j, "along j (columns)"))):
    S = {n: f(z) for n, z in Z.items()}
    for q, (v, name) in enumerate(V):
        ax = axs[r, q]; ax.axvspan(2, 4, color="#f1efe9", lw=0); out = {}
        for n, (wl, p) in S.items():
            x, y = smooth(wl, p[v]); out[n] = (wl, p[v]); ax.plot(x, y, color=col[n], lw=2, label=n, zorder=3)
        R = {f"{lo}-{hi}": out["Emulator v5"][1][(wl >= lo) & (wl < hi)].sum() / out["ACCESS-OM2"][1][(wl >= lo) & (wl < hi)].sum() for lo, hi in ((2, 4), (4, 16), (16, 64), (64, 700))}
        print(lab, name, {k: round(float(x), 1) for k, x in R.items()})
        ax.set(xscale="log", yscale="log", xlim=(150, 2)); ax.set_xticks(tk); ax.set_xticklabels(tk); ax.minorticks_off(); ax.grid(color="#e8e8e5", lw=.7, zorder=0); ax.spines[["top", "right"]].set_visible(False); ax.tick_params(labelsize=9, color="#999")
        ax.set_title(f"{name}, {lab}", fontsize=11, loc="left", color="#222"); ax.text(.97, .96, f"2–4 cells: {R['2-4']:.0f}× ACCESS", transform=ax.transAxes, ha="right", va="top", fontsize=9.5, color="#222")
        if r: ax.set_xlabel("Wavelength (grid cells)", fontsize=9.5)
        if q == 0: ax.set_ylabel("Energy (normalised field²)", fontsize=9.5)
        lo, hi = ax.get_ylim(); ax.set_ylim(lo, hi * 6)
h, l = axs[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="upper right", bbox_to_anchor=(.905, .945), ncols=2, frameon=False, fontsize=11)
fig.suptitle("Energy by wavelength, day 510 (25 June 2006), last day before the blow-up. Shaded: 2–4 cells", x=.125, y=.985, ha="left", fontsize=12.5); fig.subplots_adjust(hspace=.28, wspace=.26, top=.86)
fig.savefig("../joint/figs/spectra_day510_v5_e22.png", dpi=130, bbox_inches="tight")
