"""(1) timing with the Laplacian step compiled; (2) the multiscale terms of the 900-update network's real free-run
errors (test2_u00900_1981, 8 members, monthly means as z) by band and variable, against the pointwise MSE's split."""
import sys, time, glob, torch
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
from Experiment import native_pool as pool
dev = torch.device("cuda", 0)
grid, normalisation, coupler, step, losses, mask, area = pool.build(dev)
ms = losses[0][1]
H, W = grid.mask.shape
data = pool.TrainData([1975], grid, normalisation, dev)
ms.calibrate(coupler.to_grid(data.day_z(torch.linspace(data.first_day, data.first_day + 360, 64).long())))
g = torch.Generator(device=dev).manual_seed(0)
pred = (torch.randn(4, 6, H, W, device=dev, generator=g) * ms.ocean).requires_grad_(True)
truth = torch.zeros_like(pred)
def timeit(label):
    for _ in range(3):
        ms(pred_t=pred, target_t=truth).backward()
    torch.cuda.synchronize(); t = time.time()
    for _ in range(10):
        ms(pred_t=pred, target_t=truth).backward()
    torch.cuda.synchronize(); fb = (time.time() - t) / 10
    with torch.no_grad():
        torch.cuda.synchronize(); t = time.time()
        for _ in range(10):
            ms(pred_t=pred, target_t=truth)
        torch.cuda.synchronize(); f = (time.time() - t) / 10
    print(f"{label}: forward {f * 1e3:.0f} ms, forward+backward {fb * 1e3:.0f} ms -> {(30 * f + 10 * fb):.2f} s per 40-day batch", flush=True)
timeit("eager")
op = ms.grid_operator
eager = op.laplacian
op.laplacian = torch.compile(eager, dynamic=False)
ms_lap = op.laplacian
try:
    timeit("laplacian compiled")
except Exception as ex:
    print("compile failed:", repr(ex)[:300])
# real errors
R = "/scratch/pawsey0364/txs156/OM2-emulator/native/freerun/"
acc = torch.load(R + "accessom2_1981_2005/accessom2.pt", weights_only=False)["monthly"][:12, :6].double()
members = [torch.load(f, weights_only=False)["monthly"][:12, :6].double() for f in sorted(glob.glob(R + "test2_u00900_1981/member_*.pt"))[:8]]
import numpy as np
mid = np.cumsum([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]) - 15
for mo in (0, 1, 10):
    st = torch.tensor([nat.year_start_step(1981) + int(mid[mo]) * nat.STEPS_PER_DAY] * 1, device=dev)
    mean, std = normalisation.state(st)
    e = torch.stack([((m[mo].to(dev) - acc[mo].to(dev)) / std[0]).float() for m in members])      # (8, 6, N) z error
    e = coupler.to_grid(torch.nan_to_num(e))
    with torch.no_grad():
        b = ms.bands(e)
        energy = ((b ** 2) * ms.weight).sum((-2, -1)).mean(1)                                       # (levels, 6)
    terms = energy / ms.band_variance
    print(f"\nmonth {mo + 1} (8 members' errors): pointwise MSE {float(((e ** 2) * ms.weight).sum((-2, -1)).mean()):.3f}")
    print("  band : share of the error energy (heat salt sst sss u v) | multiscale term = energy / ACCESS-OM2 variance")
    for l in range(nat.SCALE_LEVELS):
        print(f"  {l}: " + " ".join(f"{float(energy[l, v] / energy[:, v].sum()):.2f}" for v in range(6)) + "  | "
              + " ".join(f"{float(terms[l, v]):.3g}" for v in range(6)))
    print(f"  coarsest band's share of the multiscale term: " + " ".join(f"{float(terms[-1, v] / terms[:, v].sum()):.2f}" for v in range(6))
          + "   (share of the pointwise MSE: " + " ".join(f"{float(energy[-1, v] / energy[:, v].sum()):.2f}" for v in range(6)) + ")")
