"""Are the free runs' heat bands aligned with the grid? In index space (j, i), emulator - ACCESS-OM2 column heat: the 2-D spectrum
(direction, wavelength in cells) over all-ocean windows, Arctic rows apart, and the phase lock to i, j mod 2, 4, 8."""
import numpy as np, torch, netCDF4
R = "/scratch/pawsey0364/txs156/OM2-emulator/"
tm = np.load(R + "research/joint/vbound/tmask.npy").astype(bool); c = np.flatnonzero(tm.ravel())
with netCDF4.Dataset(R + "rerun_step/output000/ocean/ocean_grid.nc") as g: lat = np.ma.filled(g["geolat_t"][:], np.nan)
print("grid rows with latitude > 65N start at j =", int(np.argmax(np.nanmin(np.where(np.isfinite(lat), lat, 90), 1) > 64)))
def G(v): g = np.full(tm.size, np.nan); g[c] = v; return g.reshape(tm.shape)
H = 32; han = np.hanning(H + 2)[1:-1]; W2 = han[:, None] * han[None]
ky = np.fft.fftfreq(H)[:, None] * np.ones((1, H)); kx = np.fft.fftfreq(H)[None] * np.ones((H, 1)); K = np.hypot(kx, ky)
def spec(d, rows, minfrac=.8):
    P = np.zeros((H, H)); n = 0
    for j in range(rows[0], rows[1] - H + 1, 8):
        for i in range(0, 360, 8):
            w = np.take(d[j:j + H], range(i, i + H), 1, mode="wrap"); ok = np.isfinite(w)
            if ok.mean() < minfrac: continue
            w = np.where(ok, w - w[ok].mean(), 0); P += np.abs(np.fft.fft2(w * W2)) ** 2; n += 1
    return P, n
for r, ts in (("joint_v4_free_epoch_024", ("2006-01", "2007-01", "2008-01")), ("joint_v4_free_epoch_016", ("2008-01",)), ("joint_aug1_abl2_ref", ("2008-01", "2012-01"))):
    m = dict(torch.load(f"{R}native/{r}/free_test.pt", weights_only=False, mmap=True)["monthly"])
    for t in ts:
        x = m[t].double().numpy()
        for nm, d in (("heat", G((x[0] - x[12]) / 1e9)), ("u", G(x[4] - x[16])), ("v", G(x[5] - x[17]))):
            for reg, rows in (("south of ~65N", (0, 240)), ("Arctic", (240, 300))):
                P, n = spec(d, rows, .8 if reg[0] == "s" else .6)
                if not n: print(r, t, reg, "no windows"); continue
                b = (K > 1 / 16) & (K < .5); ang = np.degrees(np.arctan2(np.abs(ky), np.abs(kx))); T = P[b].sum()
                alongi = P[b & (ang < 22.5)].sum() / T; alongj = P[b & (ang > 67.5)].sum() / T
                wl = [(2, 4), (4, 6), (6, 8), (8, 12), (12, 16)]; s = [P[(K > 1 / b2) & (K <= 1 / a2)].sum() for a2, b2 in wl]; s = np.array(s) / sum(s)
                print(f"{r[6:]:20s} {t} {nm:4s} {reg:14s} n={n:3d}: varies along i {alongi:.2f}, along j {alongj:.2f} (isotropic ~0.25 each) | wavelength share " + " ".join(f"{a}-{q}:{v:.2f}" for (a, q), v in zip(wl, s)))
        d = G((x[0] - x[12]) / 1e9); hp = d - .25 * (np.roll(d, 2, 1) + np.roll(d, -2, 1) + np.roll(d, 2, 0) + np.roll(d, -2, 0)); out = []
        ok = np.isfinite(hp); tot = (hp[ok] ** 2).sum(); rng = np.random.default_rng(0)
        for nm, idx in (("i", np.arange(360)[None] * np.ones((300, 1), int)), ("j", np.arange(300)[:, None] * np.ones((1, 360), int))):
            for M in (2, 4, 8):
                mn = [hp[ok & (idx % M == k)].mean() for k in range(M)]; out.append(f"{nm} mod {M}: {np.std(mn) / np.sqrt(tot / ok.sum()):.3f}")
        print("    phase lock (std of class means / rms):", ", ".join(out))
