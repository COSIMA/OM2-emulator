"""v20 full (2026-12-24) smoke test: from ACCESS-OM2's 1980-04-01 state, 16 eager steps (a day) of the full step, (1) with
the networks as built (random weights: what fresh training starts from) and (2) with the ocean network's output zeroed
(the physics alone: full fluxes over h = 30 m, convection, frazil, gravity). Each step: finite, the mixed layer's depth
within [2.3035 m, ht], |dSST| per step, SST/SSS/eta ranges"""
import os, sys, torch
os.environ.setdefault("SHARP", "0.00390625 0.00390625")
import full, fast; from full import T, nat, npl; from pathlib import Path
npl.WEATHER_PATH = Path("/scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt")
dev = torch.device("cuda"); torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
grid, norm, step, ice, joint, losses, mask, area = full.build(dev); c = step.coupler
d0 = full.day_of("1980-04-01"); data = full.Data(range(1980, 1981), grid, norm, dev); tables = npl.GridTables(grid, dev); d = torch.tensor([d0])
class Loader:
    def __init__(self): self.data, self.tables, self.device = data, tables, dev
    def request(self, days): self.days = torch.as_tensor(days)
    def get(self): return T.JointLoader.finish(self, {k: v.to(dev) for k, v in self.data.day_host(self.days).items()})
ld = Loader(); ht = joint.ht.double()
q_ = lambda x, p: float(x.flatten().kthvalue(max(1, int(p * x.numel())))[0])
def run(label, zero, n=16):
    joint.core, joint.top = joint._core, __import__("surface").budget
    joint.carry = carry = None; joint.fast = data.fast_start(d, dev); last2 = data.true_start(d, c.to_grid).last2
    l2, fr, pa = data.ice_start(d, dev); ip, ic = l2[:, :18], l2[:, 18:]; eta2 = data.eta_start(d, c.to_grid)
    torch.manual_seed(0); ld.request(d); di = ld.get(); bad = 0
    orig = step.network.forward
    if zero: step.network.forward = lambda *a, **k: orig(*a, **k) * 0
    try:
        with torch.no_grad():
            for q in range(n):
                fast.SMOKE_H = []
                s_ = torch.tensor([d0 * 16 + q - 1], device=dev); sm0, ss0 = norm.state(s_)
                x0 = c.at_ocean(last2[:, 6:].float()).double() * ss0 + sm0
                with torch.autocast("cuda", dtype=torch.float16):
                    p, inew, pa, _, fr = joint(last2, eta2, ip, ic, pa, fr, npl.step_inputs(di, q), carry)
                carry = joint.carry; s1 = s_ + 1; sm1, ss1 = norm.state(s1)
                x1 = c.at_ocean(p[:, :6].float()).double() * ss1 + sm1
                em, es = joint.eta_norm.stats(s1); eta = c.at_ocean(p[:, 6:7].float()).double()[:, 0] * es + em
                h = fast.SMOKE_H[0][0]; fin = bool(torch.isfinite(p).all() and torch.isfinite(inew).all())
                inb = bool(((h >= fast.DZT0_MOM - 1e-9) & (h <= ht.clamp_min(fast.DZT0_MOM) + 1e-9)).all())
                dsst = (x1[0, 2] - x0[0, 2]).abs(); bad += (not fin) or (not inb)
                print(f"SMOKE {label} step {q}: finite {fin}; h in bounds {inb} (min {float(h.min()):.2f} median {float(h.median()):.1f} max {float(h.max()):.0f} m); "
                      f"|dSST| median {float(dsst.median()):.2g} p99 {q_(dsst, 0.99):.2g} max {float(dsst.max()):.2g} C; "
                      f"SST {float(x1[0, 2].min()):.2f}..{float(x1[0, 2].max()):.2f}; SSS {float(x1[0, 3].min()):.2f}..{float(x1[0, 3].max()):.2f}; "
                      f"eta {float(eta.min()):.2f}..{float(eta.max()):.2f}", flush=True)
                last2 = torch.cat([last2[:, 6:], p[:, :6].float()], 1); eta2 = torch.cat([eta2[:, 1:], p[:, 6:7].float()], 1); ip, ic = ic, inew
    finally:
        step.network.forward = orig; fast.SMOKE_H = None
    print(f"SMOKE {label}: {'PASS' if bad == 0 else 'FAIL'} ({bad} bad steps)", flush=True)
run("random-init", False); run("network-zero", True)
print("SMOKE done")
