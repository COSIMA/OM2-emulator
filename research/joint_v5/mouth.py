"""the SSS budget at the Congo and Amazon cells: the freshwater climatology, its anomaly, and the growth rate the surface formula gives"""
import numpy as np, torch, full, fast
torch.Tensor.pin_memory = lambda self, *a, **k: self
from full import T, nat, npl
R = T.ROOT; tm = np.load(R / "research/joint_v5/vbound/tmask.npy").astype(bool); c = np.flatnonzero(tm.ravel()); inv = {int(x): k for k, x in enumerate(c)}
nd = nat.Normalisation(torch.load(nat.NATIVE_CACHE / "normalisation.pt", weights_only=False)); d0 = full.day_of("2005-02-01"); depth = torch.load(nat.SURFACE_DEPTH_PATH, weights_only=False)["h"]
raw = torch.load(nat.NATIVE_CACHE / "train_2005.pt", weights_only=False, mmap=True); print({k: tuple(v.shape) for k, v in raw.items() if torch.is_tensor(v)})
j3 = torch.load(T.ROOT / "ice/joint3_2005.pt", weights_only=False, mmap=True)["rest_noice"]; nonp = torch.load(nat.NATIVE_CACHE / "ugrid/rest_heat_v4_2005.pt", weights_only=False, mmap=True)["nonpme"]
for nm, (j, i) in {"Congo": (117, 292), "Amazon": (138, 230), "Amazon 2": (137, 229)}.items():
    k = inv[j * 360 + i]; out = []
    for m in range(1, 7):
        s = torch.tensor([(full.day_of(f"2005-0{m}-15")) * 16]); F0 = float(nd._flux(s)[0, 1, k]); S0 = float(nd._state(s)[0][0, 3, k]); H = float(np.clip(depth[m - 1][k], *nat.SURFACE_DEPTH_RANGE))
        a = (full.day_of(f"2005-0{m}-01") - full.day_of("2005-01-01")) * 16; riv = float(nonp[a:a + 448, k].float().mean()); rate = 86400 / (nat.RHO0 * H)
        out.append(f"{m}: mean F {F0 * 1e3:.2f}e-3, river {riv * 1e3:.2f}e-3, h {H:.1f}, S {S0:.0f}; growth by anomaly alone {-(riv - F0) * rate * 100:+.1f}%/day; missing dilution {-F0 * rate * 100:+.1f}%/day")
    print(nm); print("   " + "\n   ".join(out))
