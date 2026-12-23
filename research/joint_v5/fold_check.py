"""The tripole fold of the corner (U-point) fields, on ACCESS-OM2's monthly means: which mirror makes u(top) = -u(mirror)?"""
import numpy as np, torch
R = "/scratch/pawsey0364/txs156/OM2-emulator/"
tm = np.load(R + "research/joint/vbound/tmask.npy").astype(bool); c = np.flatnonzero(tm.ravel())
m = dict(torch.load(R + "native/joint_v4_free_epoch_024/free_test.pt", weights_only=False, mmap=True)["monthly"])
um = torch.load(R + "research/joint_v4/vbound/velocity_stats_u.pt", weights_only=False)["umask"].numpy()
def G(v): g = np.zeros(tm.size); g[c] = v; return g.reshape(tm.shape)
U = G(um) > 0; W = 360
for nm, k in (("u", 16), ("v", 17), ("SST (centre)", 14)):
    f = G(m["2006-01"][k].double().numpy()); s = 1 if "SST" in nm else -1
    for lab, r0, off in (("centres: ghost row 0 = row 299, i -> 359-i", 299, 359), ("corners: ghost row 0 = row 298, i -> 358-i", 298, 358)):
        i = np.arange(W); g0 = s * f[r0][(off - i) % W]; g1 = s * f[r0 - 1][(off - i) % W]
        M = tm if "SST" in nm else U
        ok = M[299] & M[r0][(off - i) % W] & M[298] & M[r0 - 1][(off - i) % W]
        # a smooth field crosses the fold smoothly: the second difference at the top row against the one a row lower
        d2 = f[298] - 2 * f[299] + g0; ref = f[297] - 2 * f[298] + f[299]
        print(f"{nm:13s} {lab}: second difference across / inside {np.sqrt((d2[ok]**2).mean() / (ref[ok]**2).mean()):.2f} ({ok.sum()} cells)")
    top = f[299]; 
    for off in (359, 358): 
        p = s * top[(off - np.arange(W)) % W]; ok = (top != 0) & (p != 0)
        print(f"   top row against its own mirror i -> {off}-i: rms difference / rms {np.sqrt(((top - p)[ok]**2).mean() / (top[ok]**2).mean()):.3f}")
