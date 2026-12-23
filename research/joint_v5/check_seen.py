"""where each spectral loss pushes: correct epoch 22's noisy month with each loss alone, by equal amounts, and see which noise goes"""
import os; os.environ["SPEC_WAVE"] = "1"
import numpy as np, torch; import torch.nn.functional as F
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

import time, cwt
mu2 = wave.m[0, 4, :H]; mk = lambda **k: cwt.MorletLoss(mask.view(H, W), mu2, (4, 5), 7, **k)
L = {"old": wave, "morlet s0.5": mk(smooth=0.5), "morlet s1": mk(smooth=1.0), "morlet s2": mk(smooth=2.0)}
a = tr("2005-03-15"); flat = torch.ones_like(a); I = torch.arange(W).float()
wv = (2 + torch.cos(2 * np.pi * I / W))[None, None, None].expand(1, 7, H, W).clone()
def raw(L_, x):     # unscored energy by scale along i, centres, ocean mean
    o = []
    for d, lam, h, c_, q, mc, mq, w, gi, gj, inv, sc in L_.ops:
        if d != -1: continue
        z = x * L_.m[..., :H, :]; low = z @ h.T; e = ((z @ c_.T - mc * low).square() + (z @ q.T - mq * low).square()) * w; o.append(float(e[0, 0].sum() / (w[0, 0] > 0).sum()))
    return o
m1 = L["morlet s1"]; f4 = lambda v: " ".join(f"{x:.1e}" for x in v[::4])
torch.set_flush_denormal(True)
print("OUT energy by octave: constant field", f4(raw(m1, flat)), "| one wave round the globe", f4(raw(m1, wv)), "| real heat", f4(raw(m1, a)))
row = None
L.pop("morlet s0.5")
import sys
task = int(sys.argv[1]); torch.set_num_threads(8)
class Var(cwt.MorletLoss):      # how land is loaded: kind 0 as now; 1 land as zeros, no correction or rescaling; 2 as now, scored in proportion to the ocean each wavelet sees; 3 corrected mean, not rescaled
    kind = 0
    def build(self, d, lam, smooth):
        h, c_, q, mc, mq, w, gi, gj, inv, score = super().build(d, lam, smooth)
        m = self.m if d == -2 else self.m[..., :self.H, :]
        seen = m @ h.T if d == -1 else (m.mT @ h.T).mT
        if self.kind == 1: mc, mq = mc * 0, mq * 0
        if self.kind in (1, 3): w = (w > 0).float()
        if self.kind == 2: s_ = h.shape[0]; score = score * (seen[..., ::max(1, int(lam / 4)), :] if d == -1 else seen[..., ::max(1, int(lam / 4))])
        return h, c_, q, mc, mq, w, gi, gj, inv, score
names = ["seen over 0.25", "seen over 0.1", "no limit", "seen over 0.1, short wavelet (k0 = 3)"]
Var.MIN_SEEN = (0.25, 0.1, 0.0, 0.1)[task]; Var.K0 = (6.0, 6.0, 6.0, 3.0)[task]
L = {names[task]: Var(mask.view(H, W), mu2, (4, 5), 7, smooth=2.0)}; months = ("2005-02",)
v_ = L[names[task]]; a1, a10 = tr("2005-03-15", 1), tr("2005-03-15", 10); m0 = wave.m[0, :, :H]; s_ = torch.roll(a, 8, -1); g_ = torch.roll(m0, 8, -1)[None] * m0[None]
print(f"OUT {names[task]}: 1 day later {float(v_(a1, a)):.4f}, 10 days {float(v_(a10, a)):.4f}, moved 8 cells {float(v_(s_ * g_ + a * (1 - g_), a)):.4f}; constant field's energy {max(raw(v_, flat)):.1e}", flush=True)
wet = wave.m[0, :, :H]; far = wet.clone()
for _ in range(3): far = -F.max_pool2d(-F.pad(F.pad(far[None], (1, 1, 0, 0), mode="circular"), (0, 0, 1, 1), value=0.0), 3, 1)[0]
near = wet * (1 - far)          # ocean within 3 cells of land
M = dict(torch.load(T.ROOT / "native/joint_v5_free_epoch_022r/free_test.pt", weights_only=False)["monthly"]); wet = wave.m[0, :, :H]
fine = lambda f: f - 0.25 * (torch.roll(f, 1, -2) + 2 * f + torch.roll(f, -1, -2))
for mon in months:
    s_ = torch.tensor([full.day_of(mon + "-15") * 16]); mn, sd = (x[0].double() for x in norm.state(s_))
    g = lambda x: torch.cat([c.to_grid(((x.double() - mn) / sd)[None].float()), torch.zeros(1, 1, H, W)], 1)
    p0, t = g(M[mon][:6]), g(M[mon][12:18])
    ok = torch.ones_like(wet) * wet * torch.roll(wet, 1, -2) * torch.roll(wet, -1, -2); ok[:, [0, -1]] = 0
    e0, et = fine(p0)[0].square() * ok, fine(t)[0].square() * ok
    blk = lambda z: F.avg_pool2d(z[:, None], 15)[:, 0]
    r = torch.where(blk(ok) > 0.1, blk(e0) / blk(et).clamp_min(1e-12), torch.zeros(()))              # excess by 15-cell block
    big = lambda q: torch.kron(q.float(), torch.ones(15, 15)).bool()
    bad, good = big(r > 10) & (ok > 0), big((r > 0) & (r < 2)) & (ok > 0)
    show = lambda p, k: (float((fine(p)[0, k].square() * ok[k])[bad[k]].sum() / et[k][bad[k]].sum()) if bad[k].any() else float("nan"), float((fine(p)[0, k].square() * ok[k])[good[k]].sum() / et[k][good[k]].sum()) if good[k].any() else float("nan"))
    for nm, fn in [(k_, lambda p, v_=v_: v_(p, t)) for k_, v_ in L.items()]:
        p = p0.clone(); size = 0.01
        print(f"OUT {mon} {nm}: step 0: v noise x ACCESS in bad blocks {show(p, 5)[0]:.1f}, in good blocks {show(p, 5)[1]:.2f}; SST {show(p, 2)[0]:.1f}, {show(p, 2)[1]:.2f}; share of v cells in bad blocks {float(bad[5].float().sum() / (ok[5] > 0).sum()):.2f}")
        for n in range(1, 101):
            p.requires_grad_(True); l = fn(p); d = torch.autograd.grad(l, p)[0] * wet; p = p.detach()
            if n == 1:
                q2 = d[0].square(); ex_ = (e0 - et).clamp_min(0)
                print(f"OUT {nm}: within 3 cells of land: {float(near[5].sum() / wet[5].sum()):.2f} of v cells, {float((ex_ * near)[5].sum() / ex_[5].sum()):.2f} of its extra noise, {float((q2 * near)[5].sum() / q2[5].sum()):.2f} of the push; push along fine j scales {float((fine(d)[0, 5].square() * ok[5]).sum() / (q2[5] * ok[5]).sum()):.2f}; loudest 1% of cells take {float(q2[5].flatten().topk(int(0.01 * float(wet[5].sum()))).values.sum() / q2[5].sum()):.2f} of it", flush=True)
            rms = d.square().sum((-1, -2), keepdim=True).div(wet.sum((-1, -2))[None, :, None, None]).sqrt().clamp_min(1e-20)
            p = p - size * d / rms * (p0 - t).square().mean((-1, -2), keepdim=True).sqrt()      # each variable moves by 1% of its rms error
            if n in (10, 30, 100): print(f"OUT    after {n}: v bad {show(p, 5)[0]:.1f} good {show(p, 5)[1]:.2f}; SST bad {show(p, 2)[0]:.1f} good {show(p, 2)[1]:.2f}; loss {float(l):.4f}", flush=True)
