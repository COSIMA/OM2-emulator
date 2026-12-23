"""monthly-mean current and surface errors of a free run by region (test run only: emulator columns 0-5, ACCESS 12-17)"""
import sys, numpy as np, torch
from scipy.ndimage import distance_transform_cdt
R = "/scratch/pawsey0364/txs156/OM2-emulator/"; run = sys.argv[1]
tm = np.load(R + "research/joint_v5/vbound/tmask.npy").astype(bool); c = np.flatnonzero(tm.ravel()); J = c // 360
dist = distance_transform_cdt(np.concatenate([tm] * 3, 1), "chessboard")[:, 360:720].ravel()[c]
groups = {"row 299": J == 299, "298": J == 298, "296-297": (J >= 296) & (J <= 297), "290-295": (J >= 290) & (J <= 295), "280-289": (J >= 280) & (J <= 289), "260-279": (J >= 260) & (J <= 279), "40-259 coast(1-2)": (J >= 40) & (J < 260) & (dist <= 2), "40-259 open": (J >= 40) & (J < 260) & (dist > 2), "0-39": J < 40}
M = torch.load(R + f"native/{run}/free_test.pt", weights_only=False)["monthly"]
for name, m in M:
    x = m.numpy().astype(float)
    if not np.isfinite(x[:6]).all(): break
    d = x[:6] - x[12:18]; sp = np.hypot(d[4], d[5]); ts = np.hypot(x[16], x[17])
    print(name, "current error rms (ACCESS speed rms), m/s:", "; ".join(f"{g} {np.sqrt((sp[q] ** 2).mean()):.3f} ({np.sqrt((ts[q] ** 2).mean()):.3f})" for g, q in groups.items()))
    print("        cells with current error > 1 m/s:", int((sp > 1).sum()), "; SSS error > 5:", int((np.abs(d[3]) > 5).sum()), "of which 1-2 cells from land", int(((np.abs(d[3]) > 5) & (dist <= 2)).sum()), "; SST error > 5:", int((np.abs(d[2]) > 5).sum()))
