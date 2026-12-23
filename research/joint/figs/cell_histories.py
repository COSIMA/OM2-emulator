"""daily histories of the cells that leave their range, in the window that blew up (start 1999-07-05, new loss), the old loss's same window, and ACCESS-OM2"""
import os, sys, numpy as np, torch, netCDF4
R = "/scratch/pawsey0364/txs156/OM2-emulator/"; L = lambda p, **k: torch.load(p, map_location="cpu", weights_only=False, **k)
tm = np.load(R + "research/joint_v5/vbound/tmask.npy").astype(bool); c = np.flatnonzero(tm.ravel()); at = {int(q): k for k, q in enumerate(c)}
with netCDF4.Dataset(R + "rerun_step/output000/ocean/ocean_grid.nc") as g: ht = np.ma.filled(g["ht"][:], 0).ravel()[c]
A = L(R + "native/ugrid/trainu_1999.pt", mmap=True)["daily"]; d0 = int((np.datetime64("1999-07-05") - np.datetime64("1999-01-01")).astype(int))
W = {n: {x["day"]: x for x in L(R + f"native/joint_v6_{n}_windows_016/diag_win10777.pt")} for n in ("wavelet", "oldloss")}
for nm, j, i in (("Congo mouth", 117, 292), ("N Alaska", 260, 130), ("N Alaska +1 east", 260, 131), ("N Alaska offshore", 261, 130), ("Arctic 12 m warming", 299, 156)):
    k = at[j * 360 + i]; print(f"\n{nm} ({j},{i}) depth {ht[k]:.0f} m; land neighbours N S E W:", [not tm[min(j + 1, 299), i], not tm[j - 1, i], not tm[j, (i + 1) % 360], not tm[j, i - 1]])
    print(" year round ACCESS SSS min/mean/max %.1f %.1f %.1f | column S %.1f..%.1f | speed max %.2f" % (A[:, 3, k].min(), A[:, 3, k].mean(), A[:, 3, k].max(), A[:, 1, k].min() / 1035 / ht[k], A[:, 1, k].max() / 1035 / ht[k], np.hypot(A[:, 4, k], A[:, 5, k]).max()))
    for day in (18, 20, 23, 26, 29, 32, 34, 35, 36, 38, 40):
        out = [f"{day:3d}"]
        for x in (A[d0 + day - 1], W["wavelet"].get(day, {}).get("oc"), W["oldloss"].get(day, {}).get("oc")):
            out.append("-" if x is None else "T %.1f S %.1f SST %.2f SSS %.2f u %.2f v %.2f" % (x[0, k] / 1035 / 3992 / ht[k], x[1, k] / 1035 / ht[k], x[2, k], x[3, k], x[4, k], x[5, k]))
        for n in W:
            if day in W[n]: q = W[n][day]["ice"][:, k]; out.append("ice A %.2f V %.2f" % (q[:5].sum(), q[5:10].sum()))
        print("  " + " | ".join(out))
