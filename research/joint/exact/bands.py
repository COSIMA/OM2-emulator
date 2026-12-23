"""The coastal bands: rms column heat error by distance (cells) from land, month by month; and the growth of the error there."""
import sys, numpy as np, torch
from scipy.ndimage import distance_transform_cdt as dt
R = "/scratch/pawsey0364/txs156/OM2-emulator/"
tm = np.load(R + "research/joint/vbound/tmask.npy").astype(bool); c = np.flatnonzero(tm.ravel())
w = np.concatenate([tm[:, -40:], tm, tm[:, :40]], 1); D = dt(w, metric="chessboard")[:, 40:-40].ravel()[c]
lat = np.unravel_index(c, tm.shape)[0]
for r in sys.argv[1:]:
    m = dict(torch.load(f"{R}native/{r}/free_test.pt", weights_only=False, mmap=True)["monthly"]); print("==", r)
    for t in sorted(m):
        if t[5:] not in ("01", "04", "07", "10"): continue
        x = m[t].double().numpy(); d = (x[0] - x[12]) / 1e9; q = lambda lo, hi: np.sqrt(np.mean(d[(D >= lo) & (D < hi)] ** 2))
        uv = np.sqrt(np.mean((x[4:6] - x[16:18]) ** 2)); s = np.sqrt(np.mean((x[2] - x[14]) ** 2))
        print(t, "heat rms by cells from land 1:%.2f 2:%.2f 3-4:%.2f 5-8:%.2f 9-16:%.2f 17+:%.2f" % (q(1, 2), q(2, 3), q(3, 5), q(5, 9), q(9, 17), q(17, 999)), "| SST %.2f | uv %.3f | max |uv| %.2f (ACCESS %.2f)" % (s, uv, np.abs(x[4:6]).max(), np.abs(x[16:18]).max()))
