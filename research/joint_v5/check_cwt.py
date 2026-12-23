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
print("OUT energy by octave: constant field", f4(raw(m1, flat)), "| one wave round the globe", f4(raw(m1, wv)), "| real heat", f4(raw(m1, a)))
J = torch.arange(H)[:, None]; 
for lam in (2.0, 2.2, 2.5, 3.0, 4.0):      # finest end: does a pure wave of each length show at its own scale
    y = a.clone(); v = torch.cos(2 * np.pi * J / lam) * mu2; y[0, 5] += 3 * float(a[0, 5].std()) * 0.1 * v
    pt = m1(y, a, parts=True)[:, 0, 5]; pj = pt[25:]; k = int(pj.argmax()); print(f"OUT stripes of {lam} cells along j: strongest at scale {m1.lam[k]:.2f}; along j {pj[k]:.2f}, largest along i {pt[:25].max():.3f}")
def row(nm, p, t=a): print(f"OUT {nm}: global {float(0.5 * (si(pred_t=p, target_t=t, mask=mask) + sj['ocean'](p, t, mask))):.4f} | " + " | ".join(f"{k} {float(v(p, t)):.4f}" for k, v in L.items()), flush=True)
row("itself", a); row("1 day later", tr("2005-03-15", 1)); row("10 days later", tr("2005-03-15", 10)); row("30 days later", tr("2005-03-15", 30)); row("a year earlier", tr("2004-03-15"))
m0 = wave.m[0, :, :H]
for n in (1, 2, 4, 8):      # moved cells: land cells filled from the unmoved field, so only positions change
    s_ = torch.roll(a, n, -1); g_ = torch.roll(m0, n, -1)[None] * m0[None]; row(f"moved {n} cells along i", s_ * g_ + a * (1 - g_))
m8 = mk(smooth=1.0, per_octave=8); p_ = tr("2005-03-15", 10); print(f"OUT spacing, 10 days later: 4 a doubling {float(m1(p_, a)):.4f}, 8 a doubling {float(m8(p_, a)):.4f}")
q_ = a.repeat(2, 1, 1, 1).requires_grad_()
for k, v in L.items():
    t0 = time.time(); v(q_ * 1.1, a.repeat(2, 1, 1, 1)).backward(); print(f"OUT time for 2 samples with gradient, {k}: {time.time() - t0:.1f} s; finite {bool(torch.isfinite(q_.grad).all())}", flush=True); q_.grad = None
M = dict(torch.load(T.ROOT / "native/joint_v5_free_epoch_022r/free_test.pt", weights_only=False)["monthly"]); wet = wave.m[0, :, :H]
fine = lambda f: f - 0.25 * (torch.roll(f, 1, -2) + 2 * f + torch.roll(f, -1, -2))
for mon in ("2005-02", "2005-03"):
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
    for nm, fn in [("global", lambda p: 0.5 * (si(pred_t=p, target_t=t, mask=mask) + sj["ocean"](p, t, mask)))] + [(k_, lambda p, v_=v_: v_(p, t)) for k_, v_ in L.items()]:
        p = p0.clone(); size = 0.01
        print(f"OUT {mon} {nm}: step 0: v noise x ACCESS in bad blocks {show(p, 5)[0]:.1f}, in good blocks {show(p, 5)[1]:.2f}; SST {show(p, 2)[0]:.1f}, {show(p, 2)[1]:.2f}; share of v cells in bad blocks {float(bad[5].float().sum() / (ok[5] > 0).sum()):.2f}")
        for n in range(1, 101):
            p.requires_grad_(True); l = fn(p); d = torch.autograd.grad(l, p)[0] * wet; p = p.detach()
            rms = d.square().sum((-1, -2), keepdim=True).div(wet.sum((-1, -2))[None, :, None, None]).sqrt().clamp_min(1e-20)
            p = p - size * d / rms * (p0 - t).square().mean((-1, -2), keepdim=True).sqrt()      # each variable moves by 1% of its rms error
            if n in (10, 30, 100): print(f"OUT    after {n}: v bad {show(p, 5)[0]:.1f} good {show(p, 5)[1]:.2f}; SST bad {show(p, 2)[0]:.1f} good {show(p, 2)[1]:.2f}; loss {float(l):.4f}", flush=True)
