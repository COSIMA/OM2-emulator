import sys, numpy as np, torch
R = "/scratch/pawsey0364/txs156/OM2-emulator/"
tm = np.load(R + "research/joint/vbound/tmask.npy").astype(bool); c = np.flatnonzero(tm.ravel()); g0 = lambda v: (lambda g: (g.__setitem__(c, v), g.reshape(tm.shape))[1])(np.full(tm.size, np.nan))
w = np.pad(tm, ((1, 1), (0, 0))); w = np.concatenate([w[:, -1:], w, w[:, :1]], 1); coast = tm & ~(w[:-2, 1:-1] & w[2:, 1:-1] & w[1:-1, :-2] & w[1:-1, 2:])
names = ("heat GJ/m2", "salt", "SST", "SSS", "u", "v"); sc = (1e9, None, 1, 1, 1, 1)
for r in ("joint_v4_free_epoch_016", "joint_aug1_abl2_ref"):
    m = dict(torch.load(f"{R}native/{r}/free_test.pt", weights_only=False, mmap=True)["monthly"])
    for t in ("2005-04", "2005-07", "2006-01", "2006-07", "2007-01"):
        x = m[t].double().numpy(); d = g0((x[0] - x[12]) / 1e9); out = []
        for k in (2, 3, 4, 6, 8, 12, 16):     # share of error variance by zonal wavelength, rows without land gaps handled by 0-fill
            pass
        z = np.nan_to_num(d); F = np.abs(np.fft.rfft2(z)) ** 2; ky = np.abs(np.fft.fftfreq(300))[:, None]; kx = np.fft.rfftfreq(360)[None]; wt = np.full(F.shape, 2.); wt[:, 0] = 1; F = F * wt
        K = np.sqrt(ky ** 2 + kx ** 2); tot = F.sum(); s = lambda a, b: F[(K >= 1 / b) & (K < 1 / a)].sum() / tot
        e2 = np.nanmean(d ** 2); print(r[6:18], t, f"rms {e2 ** .5:.2f} | wavelength <3: {s(.1, 3):.2f} 3-6: {s(3, 6):.2f} 6-12: {s(6, 12):.2f} 12-30: {s(12, 30):.2f} >30: {s(30, 1e9):.2f} | coast share {np.nansum(d[coast] ** 2) / np.nansum(d ** 2):.2f} (cells {coast.sum() / tm.sum():.2f}) | top 1% cells {np.sort(d[tm] ** 2)[-698:].sum() / np.nansum(d ** 2):.2f}")
        if t == "2007-01" and "v4" in r:
            for q in np.argsort(-np.nan_to_num(np.abs(d)).ravel())[:10]: j, i = divmod(q, 360); print("   worst", j, i, round(float(d[j, i]), 1), "coast", bool(coast[j, i]))
    
