"""The multiscale error (native.MultiscaleError) on the real grid: degrees, correctness (bands add up, basin sums kept,
backward = autograd through the plain recurrence, the response to a zonal wave), band variances of ACCESS-OM2, timing."""
import sys, time, math, torch
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
from Experiment import native_pool as pool
dev = torch.device("cuda", 0)
grid, normalisation, coupler, step, losses, mask, area = pool.build(dev)
ms = losses[0][1]
print("degrees per smoothing (2..128 cells):", [int((r != 0).nonzero().max()) for r in ms.coefficients.cpu()], "-> one shared recurrence of", ms.coefficients.shape[1] - 1, "Laplacians")
H, W = grid.mask.shape
g = torch.Generator(device=dev).manual_seed(0)
e = torch.randn(2, 6, H, W, device=dev, generator=g) * ms.ocean
b = ms.bands(e)
print("bands add up: max |sum - e|", float((b.sum(0) - e).abs().max()))
s = b[1:].flip(0).cumsum(0).flip(0)          # s_l
print("unweighted ocean sum kept by each smoothing (scalar channel 0), relative:", [f"{float((s[l, :, 0].sum() / e[:, 0].sum() - 1)):.1e}" for l in range(len(s))])
# backward against autograd through the plain recurrence
x = e[:1].clone().requires_grad_(True)
w = torch.randn(ms.coefficients.shape[0], 1, 6, H, W, device=dev, generator=g)
out = nat._Smooth.apply(x, ms.coefficients, ms.grid_operator.laplacian)
(gx,) = torch.autograd.grad((out * w).sum(), x)
def plain(x):
    A = lambda v: -0.25 * ms.grid_operator.laplacian(v) - v
    c = ms.coefficients
    t0, t1 = x, A(x); y = c[:, 0, None, None, None, None] * t0 + c[:, 1, None, None, None, None] * t1
    for n in range(2, c.shape[1]):
        t0, t1 = t1, 2 * A(t1) - t0; y = y + c[:, n, None, None, None, None] * t1
    return y
x2 = e[:1].clone().requires_grad_(True)
(gp,) = torch.autograd.grad((plain(x2) * w).sum(), x2)
print("backward vs autograd: max rel diff", float((gx - gp).abs().max() / gp.abs().max()))
# response to a zonal wave on near-equatorial ocean rows, against exp(-k^2 w^2 / 24)
row = H // 2
for wl in (8, 32, 128):
    k = 2 * math.pi / wl
    f = torch.zeros(1, 6, H, W, device=dev); f[0, 2, row - 3:row + 4] = torch.cos(k * torch.arange(W, device=dev)) ; f = f * ms.ocean
    sm = nat._Smooth.apply(f, ms.coefficients, ms.grid_operator.laplacian)
    ratios = []
    for l, width in enumerate(2 ** torch.arange(1, nat.SCALE_LEVELS)):
        got = float((sm[l, 0, 2, row] * f[0, 2, row]).sum() / (f[0, 2, row] ** 2).sum())
        ratios.append(f"{int(width)}:{got:.2f}/{math.exp(-k ** 2 * float(width) ** 2 / 24):.2f}")
    print(f"wavelength {wl} cells, response got/ideal by width (row-band, coasts nearby): " + " ".join(ratios))
# band variances from ACCESS-OM2 (1975)
data = pool.TrainData([1975], grid, normalisation, dev)
days = torch.linspace(data.first_day, data.first_day + 360, 64).long()
ms.calibrate(coupler.to_grid(data.day_z(days)))
print("band variance of ACCESS-OM2 daily z (rows band 0..7 = 1 cell .. >128 cells; cols heat salt sst sss u v):")
for l in range(nat.SCALE_LEVELS):
    print(f"  band {l}: " + " ".join(f"{v:.3g}" for v in ms.band_variance[l].tolist()))
print("sum over bands:", " ".join(f"{v:.3g}" for v in ms.band_variance.sum(0).tolist()))
# timing: 4 runs (BATCH_PER_GPU), forward + backward, as one scored gradient day; and forward only
pred = (torch.randn(4, 6, H, W, device=dev, generator=g) * ms.ocean).requires_grad_(True)
truth = torch.zeros_like(pred)
for _ in range(2):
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
print(f"timing, 4 runs: forward {f * 1e3:.0f} ms, forward+backward {fb * 1e3:.0f} ms; a 40-day window with 10 gradient days: "
      f"{(30 * f + 10 * fb):.2f} s extra per batch (a batch is ~15 s now)")
print("peak memory GB", torch.cuda.max_memory_allocated() / 1e9)
