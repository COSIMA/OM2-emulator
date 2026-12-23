"""What the training's spectral loss sees of the free run's noise: log10 energy ratio (emulator / ACCESS-OM2) in z, monthly means,
by wavelength in cells, along rows (as the loss) and along columns (which it does not look at); and the loss's own value."""
import sys, numpy as np, torch
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
from Emulator.om2_loss_functions import spectral_loss
import xarray as xr
from Experiment import native_pool as npl
R = "/scratch/pawsey0364/txs156/OM2-emulator/"
tm = np.load(R + "research/joint/vbound/tmask.npy").astype(bool); c = torch.from_numpy(np.flatnonzero(tm.ravel()))
nd = torch.load(nat.NATIVE_CACHE / "normalisation.pt", weights_only=False); u = torch.load(nat.NATIVE_CACHE / "ugrid" / "normalisation_u.pt", weights_only=False)
n = nat.Normalisation(nd)
with torch.no_grad():
    n.state_mean[:, 4:6] = u["state_mean"].double(); n.state_var[:, 4:6] = u["state_var"].double(); n.state_std_floor[4:6] = u["state_std_floor"].double()
with xr.open_dataset(npl.GRID_PATH) as g: rl = npl.grid_row_length_km(g["geolat_t"].values, g["geolon_t"].values)
L = spectral_loss(row_length_km=rl, n_lon=360); mask = torch.from_numpy(tm.astype("float32"))[None, None]
m = dict(torch.load(R + "native/joint_v4_free_epoch_024/free_test.pt", weights_only=False, mmap=True)["monthly"])
names = ["heat", "salt", "SST", "SSS", "u", "v"]; wl = [(2, 4), (4, 8), (8, 16), (16, 64)]
def G(x): o = torch.zeros(6, 300 * 360); o[:, c] = x.float(); return o.view(1, 6, 300, 360)
def E(z, ax):
    k = np.fft.rfftfreq(z.shape[ax]); p = torch.fft.rfft(z, dim=ax).abs().square(); p = p.sum(-2 if ax == -1 else -1)[0].numpy(); return [p[:, (k > 1 / b) & (k <= 1 / a)].sum(1) for a, b in wl]
for t in ("2005-02", "2005-03", "2005-07", "2006-01", "2008-01"):
    x = m[t].double(); day = int((np.datetime64(t + "-15") - np.datetime64(f"{nat.FIRST_YEAR}-01-01")).astype(int)); mean, std = n.state(torch.tensor([day * nat.STEPS_PER_DAY]))
    z = [G((x[s:s + 6] - mean[0]) / std[0]) for s in (0, 12)]
    tot = [float(L(pred_t=z[0][:, [v]], target_t=z[1][:, [v]], mask=mask)) for v in (0, 4, 5)]
    print(f"== {t}: spectral loss heat {tot[0]:.4f} u {tot[1]:.4f} v {tot[2]:.4f}; rms z error heat {float((z[0]-z[1])[0,0][tm].pow(2).mean().sqrt()):.2f} u {float((z[0]-z[1])[0,4][tm].pow(2).mean().sqrt()):.2f}")
    for nm, ax in (("along i (seen)", -1), ("along j (unseen)", -2)):
        e, a = E(z[0], ax), E(z[1], ax); print(f"   {nm:17s} energy ratio emulator/ACCESS " + "; ".join(f"{names[v]} " + " ".join(f"{p}-{q}:{e[b][v] / a[b][v]:.1f}x" for b, (p, q) in enumerate(wl)) for v in (0, 4, 5)))
