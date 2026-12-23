"""v11b on CPU (2026-12-20): eta in flux form (+ v11's bounds). The guarantee itself: a deliberately wild network (every
weight perturbed so its outputs are several typical steps' changes each step) from ACCESS-OM2 (1995-03-01) for 30 days
must stay finite, keep column means / SST / SSS within the global range they started in (bar surface fluxes), keep
currents under the CFL limit and keep the ocean's volume (area mean of eta) moving only by the prescribed part. Then
the zero-output network (a fresh start) and a training window's gradient."""
import os, time, numpy as np, torch
torch.Tensor.pin_memory = lambda self, *a, **k: self
import full, fast; from full import T, nat, npl; from pathlib import Path
npl.WEATHER_PATH = Path("/scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt"); dev = torch.device("cpu"); torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
class Loader:
    def __init__(self, data, tables): self.data, self.tables, self.device = data, tables, dev
    def request(self, days): self.days = torch.as_tensor(days)
    def get(self): return T.JointLoader.finish(self, self.data.day_host(self.days))
grid, norm, step, ice, joint, losses, mask, area = full.build(dev); joint.core = joint._core; c = step.coupler
zero = {k: v.clone() for k, v in step.network.state_dict().items()}
seen = []
A = c.cell_area.double(); mass = nat.RHO0 * joint.ht
def run(name, n):
    day = full.day_of("1995-03-01"); data = full.Data(range(1995, 1996), grid, norm, dev); d = torch.tensor([day])
    last2 = data.true_start(d, c.to_grid).last2; ip, fr, pa = data.ice_start(d, dev); eta2 = data.eta_start(d, c.to_grid); ic, ip = ip[:, 18:], ip[:, :18]
    loader = Loader(data, npl.GridTables(grid, dev)); carry = None
    def vol(e2, steps):
        em, es = joint.eta_norm.stats(torch.tensor([steps])); return float((c.at_ocean(e2[:, 1:2].float())[0, 0].double() * es[0] + em[0]).mul(A).sum() / A.sum())
    em0 = None
    with torch.no_grad():
        for dd in range(n):
            loader.request(torch.tensor([day + dd])); D = loader.get()
            for k in range(16):
                st = (day + dd) * 16 + k
                v0 = vol(eta2, st - 1); p, inew, pn, split, fr = joint(last2, eta2, ip, ic, pa, fr, T.npl.step_inputs(D, k), carry); carry = joint.carry
                last2 = torch.cat([last2[:, 6:], p[:, :6].float()], 1); eta2 = torch.cat([eta2[:, 1:], p[:, 6:7].float()], 1); ip, ic, pa = ic, inew, pn
                v1 = vol(eta2, st)
                emb, _ = joint.eta_norm.stats(torch.tensor([st - 1])); emn, _ = joint.eta_norm.stats(torch.tensor([st]))
                presc = float(((emn - emb)[0] * A).sum() / A.sum()); dv = v1 - v0 - presc
            sm, ss = norm.state(torch.tensor([(day + dd) * 16 + 15]))
            e = c.at_ocean(p[:, :6].float()).double()[0] * ss[0] + sm[0]; a = data.day_z(torch.tensor([day + dd]))[0].double() * ss[0] + sm[0]
            tc, sc = e[0] / (nat.CP0 * mass), e[1] / mass; speed = e[4:6].norm(dim=0); em, es = joint.eta_norm.stats(torch.tensor([(day + dd) * 16 + 15]))
            eta = c.at_ocean(p[:, 6:7].float())[0, 0].double() * es[0] + em[0]
            if dd in (0, 1, 2, 4, 9, 14, 19, 29) or not torch.isfinite(p).all():
                print(f"SMOKE {name} day {dd + 1}: finite {bool(torch.isfinite(p).all())}; network output std {np.mean(seen[-16:]):.2f}; RMS vs ACCESS SST {float((e[2] - a[2]).pow(2).mean().sqrt()):.3f} C; "
                      f"column T {float(tc.min()):.2f}..{float(tc.max()):.2f} C, S {float(sc.min()):.2f}..{float(sc.max()):.2f}, SST {float(e[2].min()):.2f}..{float(e[2].max()):.2f}, SSS {float(e[3].min()):.2f}..{float(e[3].max()):.2f}, "
                      f"top speed {float(speed.max()):.2f} m/s (over the CFL limit: {int((speed > joint.cfl_speed * 1.0001).sum())} cells), eta {float(eta.min()):.2f}..{float(eta.max()):.2f} m "
                      f"(outside +-min(ht/2, 10 m): {int((eta.abs() > torch.clamp(0.5 * joint.ht, max=fast.ETA_MAX) + 1e-6).sum())}); last step's volume change beyond the prescribed {dv:.2e} m", flush=True)
            if not torch.isfinite(p).all(): break
run("zero-output network (fresh start)", 3)
pass
g = torch.Generator().manual_seed(1)
with torch.no_grad():
    for p_ in step.network.parameters(): p_.add_(torch.randn(p_.shape, generator=g) * 0.05 * (p_.std() if p_.numel() > 1 and float(p_.std()) > 0 else 1.0))
k_wild = float(os.environ.get("WILD", "1"))
if k_wild != 1: step.network.register_forward_hook(lambda m, i, o: o * k_wild)       # outputs this many times larger
step.network.register_forward_hook(lambda m, i, o: seen.append(float(o.float().std())))
run(f"wild network x{k_wild:g}", 30)
step.network.load_state_dict(zero); t = time.time()
day = full.day_of("1995-03-01"); data = full.Data(range(1995, 1996), grid, norm, dev); d = torch.tensor([day])
out = fast.window(joint, data, Loader(data, npl.GridTables(grid, dev)), d.repeat_interleave(T.MEMBERS), 1, {0}, losses, mask, area, dev, T.MEMBERS, backward=lambda l: l.backward(), parts_out=[])
gn = sum(float(p.grad.norm() ** 2) for p in step.network.parameters() if p.grad is not None) ** .5
print(f"SMOKE window, fresh network: loss {float(out[0]):.4f}, ocean gradient {gn:.3g}, finite {all(torch.isfinite(p.grad).all() for p in step.network.parameters() if p.grad is not None)}; {time.time() - t:.0f} s", flush=True)
