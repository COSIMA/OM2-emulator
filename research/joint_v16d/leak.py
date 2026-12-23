import torch, baro, sys
torch.set_num_threads(16); B = baro.Barotropic("cpu"); torch.manual_seed(0); H, W = B.tm.shape; z = torch.zeros(1, H, W, dtype=torch.float64); s = (z, z, z); a = B.tm / B.ra.clamp_min(1e-30) * B.tm
sm = lambda x: torch.nn.functional.avg_pool2d(x[None], 9, 1, 4)[0]
tx, ty = sm(torch.randn(1, H, W).double()), sm(torch.randn(1, H, W).double()); q = torch.randn(1, H, W).double() * 1e-3 * B.tm; q = q - (q * a).sum() / a.sum() * B.tm
for k in range(1, 81):
    s = B(*s, tx, ty, q if k < 40 else z)
    if k % 40 == 0: print(f"LEAK step {k}: mean sea level {float((s[0] * a).sum() / a.sum()):.1e} m, largest {float(s[0].abs().max()):.2f} m", flush=True)
