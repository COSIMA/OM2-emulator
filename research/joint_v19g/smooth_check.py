"""full.hotspot_smoother on a saved free-run state, on CPU"""
import os, sys, types, numpy as np, torch; sys.path.insert(0, ".")
os.environ.setdefault("MODE", "eval")
import full
R = "/scratch/pawsey0364/txs156/OM2-emulator/native/"; H, W = 300, 360
cells = np.flatnonzero(np.load("vbound/tmask.npy").astype(bool).ravel()); idx = torch.as_tensor(cells)
def to_grid(x): o = x.new_zeros(*x.shape[:-1], H * W); o[..., idx] = x; return o.view(*x.shape[:-1], H, W)
std = torch.full((1, 6, cells.size), .05, dtype=torch.float64); c = types.SimpleNamespace(to_grid=to_grid, normalisation=types.SimpleNamespace(state=lambda s: (std * 0, std)))
s = torch.load(R + "joint_v6_wavelet_free_016/state_test_150.pt", map_location="cpu", weights_only=False)
p = torch.cat([s["last2"][:, 6:], s["eta2"][:, 1:]], 1)
for box in ("70,79,125,160", "68,80,55,105"):
    f = full.hotspot_smoother(c, cells, box, "cpu"); q = p; 
    for k in range(16): q = f(q, None)
    ch = (q != p).any(1)[0]; print(box, "finite", bool(torch.isfinite(q).all()), "rows changed", ch.any(1).nonzero().min().item(), ch.any(1).nonzero().max().item(), "cells", int(ch.sum()), "heat/salt/SST/SSS unchanged", bool((q[:, :4] == p[:, :4]).all()))
    for n, v in (("u", 4), ("v", 5), ("eta", 6)): print("  ", n, "largest |z| inside before/after one day", round(float(p[0, v][ch].abs().max()), 2), round(float(q[0, v][ch].abs().max()), 2))
