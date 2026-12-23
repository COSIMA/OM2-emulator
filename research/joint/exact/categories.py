"""2. Category thickness bounds (kcatbound=0): CICE's output vs the emulator's free-run ice states."""
import glob, numpy as np, torch
from common import open_seg, reader
d = open_seg(0); hmax = np.asarray(d["NCAT"][:], float); lo = np.concatenate([[0.0], hmax[:-1]])
print("bounds:", [f"{a:.3f}-{b:.3f}" for a, b in zip(lo, hmax)])
def frac_out(a, v, thr=1e-4):
    out = []
    for c in range(5):
        m = a[c] > thr
        h = v[c][m] / a[c][m]
        top = hmax[c] if c < 4 else np.inf
        out.append(((h < lo[c] * (1 - 1e-3)) | (h > top * (1 + 1e-3))).mean() if m.any() else np.nan)
    return out
for seg, lab in ((0, "Jan 1970"), (2, "Jul 1970")):
    g = reader(open_seg(seg), 30 * 16, 32 * 16)
    a = [np.nan_to_num(g("aicen_1", c)) for c in range(5)]; v = [np.nan_to_num(g("vicen_1", c)) for c in range(5)]
    print(f"CICE {lab}: fraction of ice-covered cells outside the category bounds, cat 1-5:", [f"{x:.2e}" for x in frac_out(a, v)])
for f in sorted(glob.glob("/scratch/pawsey0364/txs156/OM2-emulator/native/joint_aug1_damp/state_test_*.pt"))[:1] + \
         sorted(glob.glob("/scratch/pawsey0364/txs156/OM2-emulator/native/joint_damp/state_test_*.pt"))[:1]:
    s = torch.load(f, map_location="cpu", weights_only=False)
    x = s["ice_cur"][0].double().numpy()
    print(f"emulator {f.split('native/')[1]} (day {s['day']}): outside, cat 1-5:", [f"{y:.3f}" for y in frac_out(x[0:5], x[5:10])],
          " median h per cat:", [f"{np.median(x[5 + c][x[c] > 1e-4] / x[c][x[c] > 1e-4]):.2f}" for c in range(5)])
