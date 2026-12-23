"""the wavelet loss: a real field moved by a few cells; false fine energy at coasts"""
import os; os.environ["SPEC_WAVE"] = "1"
import numpy as np, torch
torch.Tensor.pin_memory = lambda self, *a, **k: self
import full, fast; from full import T, nat, npl; from pathlib import Path
npl.WEATHER_PATH = Path("/scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt"); dev = torch.device("cpu")
grid, norm, step, ice, joint, losses, mask, area = full.build(dev); c = joint.step.coupler; _, (w, si, sj, wave, wi) = losses; H, W = 300, 360
data = full.Data(range(2004, 2006), grid, norm, dev)
tr = lambda t, k=0: c.to_grid(torch.cat([data.day_z(torch.tensor([full.day_of(t) + k])), data.eta_day_z(torch.tensor([full.day_of(t) + k]))[:, None]], 1)).float()
glob = lambda p, t: float(0.5 * (si(pred_t=p, target_t=t, mask=mask) + sj["ocean"](p, t, mask)))
a = tr("2005-03-15"); m = mask.view(H, W).float(); base = {}
print("OUT windows scored by scale:", [int((q[0, 0] >= wave.MIN_WET).sum()) for q in wave.wet], "ACCESS on itself:", float(wave(a, a)))
def say(nm, p, t=a): base[nm] = (float(wave(p, t)), glob(p, t)); pt = wave(p, t, parts=True)[:, 0].mean(1); print(f"OUT {nm}: wavelet {base[nm][0]:.4f}, global {base[nm][1]:.4f}; by scale along i {' '.join(f'{x:.3f}' for x in pt[:6])} | along j {' '.join(f'{x:.3f}' for x in pt[6:])}", flush=True)

b = tr("2005-03-15"); wet = wave.m[0, :, :H]
for n in (1, 2, 4, 8):      # everything moved n cells along i; scored only where both the moved and the true cell are ocean
    both = wet * torch.roll(wet, n, -1); old = wave.m, wave.norm, wave.wet
    wave.m = wave.extend(both[None], sign=1.0); wave.norm = {(d, l): wave.blur(wave.m, d, l).clamp_min(1e-6) for d in (-1, -2) for l in range(6)}; wave.wet = [wave.pool(wave.m, l) for l in range(6)]
    say(f"the same real day moved {n} cells along i", torch.roll(b, n, -1) * both, b * both); wave.m, wave.norm, wave.wet = old
# a field with no fine scales at all (one wave round the globe, plus a constant): energy seen at each scale, by treatment of land
I = torch.arange(W).float(); f = (2 + torch.cos(2 * math.pi * I / W))[None, None, None].expand(1, 7, H, W) if False else (2 + torch.cos(2 * np.pi * I / W))[None, None, None].expand(1, 7, H, W).clone()
def energy(x, renorm):
    out = []; a = wave.extend(x, ) ; a = torch.where(wave.is_u[:, None, None], wave.extend(x, 1.0), a) * wave.m
    for l in range(6):
        q = wave.blur(a, -1, l); q = q / wave.norm[-1, l] * wave.m if renorm else q * wave.m
        out.append(float(((a - q)[0, 0, :H].square().sum() / wet[0].sum()))); a = q
    return out
print("OUT smooth field, false energy at scales 2-4 .. 64-128: land as zeros", " ".join(f"{x:.1e}" for x in energy(f, False)), "| ocean cells only", " ".join(f"{x:.1e}" for x in energy(f, True)))
real = energy(b, True); z = energy(b, False); print("OUT real heat field: land as zeros / ocean only, ratio by scale", " ".join(f"{p / q:.2f}" for p, q in zip(z, real)))
