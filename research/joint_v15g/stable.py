"""is the barotropic step stable by itself? no wind, a rough start; its energy over 25 days. argv: SHARP is taken from the environment"""
import os, time, torch, baro
torch.set_num_threads(16); B = baro.Barotropic("cpu"); torch.manual_seed(0); H, W = B.tm.shape; a = B.tm / B.ra.clamp_min(1e-30) * B.tm; z = torch.zeros(1, H, W, dtype=torch.float64)
s = (torch.randn(1, H, W).double() * B.tm, torch.randn(1, H, W).double() * 1e3 * B.um, torch.randn(1, H, W).double() * 1e3 * B.um); t0 = time.time()
for k in range(1, 401):
    s = B(*s, z, z, z)
    if k in (1, 4, 16, 48, 100, 200, 300, 400): i = int(s[0].abs().argmax()); print(f"STABLE sharp {baro.SHARP:.4f} {baro.SHARP_UV:.4f} step {k}: rms {float(s[0].pow(2).mean().sqrt()):.2e} m, largest {float(s[0].abs().max()):.2e} at {divmod(i, W)}, flow {float(s[1].abs().max()):.2e}; {time.time() - t0:.0f} s", flush=True)
