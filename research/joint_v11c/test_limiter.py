import torch, numpy as np, sys
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment.native import FaceTransport
mask = torch.from_numpy(np.load("vbound/tmask.npy").astype(float)); H, W = mask.shape
ft = FaceTransport(mask).double(); g = torch.Generator().manual_seed(0)
area = torch.rand(H, W, generator=g, dtype=torch.float64) * 1e9 + 1e8
level = torch.rand(1, 1, H, W, generator=g, dtype=torch.float64) * 10
for big in (1e3, 1e6, 1e9, 1e12):
    e = torch.randn(1, 1, H, W, generator=g, dtype=torch.float64) * big; n = torch.randn(1, 1, H, W, generator=g, dtype=torch.float64) * big
    scale = torch.ones(1, 1, H, W, dtype=torch.float64)
    oe, on, of = ft.transports(e, n, scale)
    room = (level * area) * mask
    oe, on, of, _ = ft.limit(oe, on, of, torch.full_like(room, 1e300), room)
    new = level + ft.converge(oe, on, of) / area
    bad = ((new < -1e-9) & (mask > 0)); print(f"big {big:g}: cells below 0 after the limiter {int(bad.sum())}, min {float(new[mask[None, None] > 0].min()):.3g}; total change {float((ft.converge(oe, on, of) * mask).sum()):.3g}", flush=True)
    if bad.any():
        j, i = [int(x) for x in torch.nonzero(bad[0, 0])[0]]; print("  first bad", j, i, "row of", H, flush=True)
