"""the wavelet loss: zero on itself; blind spots; noise against natural differences; the fold"""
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
say("another real day: 1 day later", tr("2005-03-15", 1)); say("10 days later", tr("2005-03-15", 10)); say("30 days later", tr("2005-03-15", 30)); say("same day a year earlier", tr("2004-03-15"))
J, I = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij"); mu = wave.m[0, 4, :H]
fine = lambda f: f - 0.25 * (torch.roll(f, 1, -2) + 2 * f + torch.roll(f, -1, -2))
amp = float((fine(a[0, 5]) * mu).square().mean().sqrt())
for nm, box in (("N Atlantic, 16 x 16 cells", (J >= 220) & (J < 236) & (I >= 240) & (I < 256)), ("the fold's top 8 rows, 40 wide", (J >= 292) & (I >= 90) & (I < 130)), ("everywhere", J >= 0)):
    p = a.clone(); p[0, 5] += (10 * amp * (-1.0) ** J * box) * mu; say(f"2-cell stripes along j in v, 10 x its usual fine noise, {nm} ({int((box * mu).sum())} wet cells)", p)
# the fold: a patch at one end of the top row's line and the same patch seen from the other side give the same loss
M = dict(torch.load(T.ROOT / "native/joint_v5_free_epoch_022r/free_test.pt", weights_only=False)["monthly"])
for mon in ("2005-02", "2005-03", "2005-04"):
    s_ = torch.tensor([full.day_of(mon + "-15") * 16]); mn, sd = (x[0].double() for x in norm.state(s_)); g = lambda x: torch.cat([c.to_grid(((x.double() - mn) / sd)[None].float()), torch.zeros(1, 1, H, W)], 1)
    say(f"epoch 22's free run, mean of {mon}", g(M[mon][:6]), g(M[mon][12:18])); 
other = torch.zeros(1, 7, H, W); fl = a.flip(-1); 
f1 = torch.zeros(1, 7, H, W); f1[0, 0, 299, 100] = 1; f2 = torch.zeros(1, 7, H, W); f2[0, 0, 299, 259] = 1
e1, e2 = wave.extend(f1), wave.extend(f2); print("OUT fold, centres: the ghost of (299,100) lies at", torch.nonzero(e1[0, 0, 300:])[0].tolist(), "expected [0, 259]")
f1 = torch.zeros(1, 7, H, W); f1[0, 4, 298, 100] = 1; e1 = wave.extend(f1); print("OUT fold, corners: the ghost of (298,100) lies at", torch.nonzero(e1[0, 4, 300:])[0].tolist(), "expected [0, 258], sign", float(e1[0, 4, 300:].sum()))
p = a.clone().requires_grad_(); l = wave(p * 1.1, a); l.backward(); print("OUT gradient finite:", bool(torch.isfinite(p.grad).all()), "on land:", float((p.grad * (1 - wave.m[..., :H, :])).abs().max()))
