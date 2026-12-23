"""v13 on CPU (2026-12-21): MOM's sea-level smoothing: how a 3 m bump in the cells that failed decays, the volume, a day's rollout with and without it, a training window's gradient"""
import os, time, numpy as np, torch
torch.Tensor.pin_memory = lambda self, *a, **k: self
import full, fast; from full import T, nat, npl; from pathlib import Path
npl.WEATHER_PATH = Path("/scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt"); dev = torch.device("cpu"); torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
class Loader:
    def __init__(self, data, tables): self.data, self.tables, self.device = data, tables, dev
    def request(self, days): self.days = torch.as_tensor(days)
    def get(self): return T.JointLoader.finish(self, self.data.day_host(self.days))
t0 = time.time(); grid, norm, step, ice, joint, losses, mask, area = full.build(dev); joint.core = joint._core; c = step.coupler
A = c.cell_area.double(); W = grid.mask.shape[1]; cells = {int(q): n for n, q in enumerate(grid.ocean_cells)}; k0 = [x.clone() for x in (joint.smooth_e, joint.smooth_n, joint.smooth_f)]
def smooth(x):      # one step of the smoothing alone, x (N,) m
    a = c.to_grid(x[None, None]); f = step.faces
    return x + c.at_ocean(f.converge(joint.smooth_e * (a - torch.roll(a, -1, -1)), joint.smooth_n * (a - torch.roll(a, -1, -2)), joint.smooth_f * (a[:, :, -1] - a[:, :, -1].flip(-1))))[0, 0] / A
for j_, i_ in ((236, 186), (249, 246), (274, 157), (279, 266), (299, 145), (248, 245), (275, 262), (276, 153), (138, 229)):
    n = cells[j_ * W + i_]; x = torch.zeros(len(A), dtype=torch.float64); x[n] = 3.0; v0 = float((x * A).sum()); p = []
    for q in range(48): x = smooth(x); p.append(float(x[n]))
    ck = c.at_ocean(((-1.0) ** (torch.arange(grid.mask.shape[0])[:, None] + torch.arange(W)[None]))[None, None].double())[0, 0]; y = smooth(ck)
    print(f"SMOKE bump of 3 m at ({j_},{i_}): {p[15]:.2f} after a day, {p[47]:.2f} after 3; volume kept to {abs(float((x * A).sum()) / v0 - 1):.1e}; a checkerboard there falls {100 * (1 - float(y[n] / ck[n])):.1f}% a step", flush=True)
s = torch.load("/scratch/pawsey0364/txs156/OM2-emulator/native/joint_v12_bare/snapshots/epoch_013.pt", map_location="cpu", weights_only=False)
step.network.load_state_dict(s["network"]); ice.unet.load_state_dict(s["ice"])
day = full.day_of("1995-03-01"); data = full.Data(range(1995, 1996), grid, norm, dev); d = torch.tensor([day]); tables = npl.GridTables(grid, dev)
sm, ss = norm.state(torch.tensor([day * 16 + 15])); acc = data.day_z(d)[0].double() * ss[0] + sm[0]; em, es = joint.eta_norm.stats(torch.tensor([day * 16 + 15])); wet = joint.umask > 0
for name, z in (("without smoothing", 0.0), ("with smoothing", 1.0)):
    [getattr(joint, m).copy_(x * z) for m, x in zip(("smooth_e", "smooth_n", "smooth_f"), k0)]; torch.manual_seed(0); joint.carry = None; e7 = 0
    last2 = data.true_start(d, c.to_grid).last2; l2, fr, pa = data.ice_start(d, dev); ip, ic = l2[:, :18], l2[:, 18:]; eta2 = data.eta_start(d, c.to_grid)
    ld = Loader(data, tables); ld.request(d); di = ld.get(); carry = None; tot = 0
    with torch.no_grad():
        for q in range(16):
            p, inew, pa, _, fr = joint(last2, eta2, ip, ic, pa, fr, npl.step_inputs(di, q), carry); carry = joint.carry
            last2 = torch.cat([last2[:, 6:], p[:, :6].float()], 1); eta2 = torch.cat([eta2[:, 1:], p[:, 6:7].float()], 1); ip, ic = ic, inew; tot = tot + c.at_ocean(p[:, :6].float()).double()[0] / 16; e7 = e7 + c.at_ocean(p[:, 6:7].float())[0, 0].double() / 16
    eta = e7 * es[0] + em[0]; ae = torch.load(nat.NATIVE_CACHE / "ugrid" / "eta_1995.pt", weights_only=False, mmap=True)["daily"][day - nat.year_start_step(1995) // 16].double(); de = eta - ae
    print(f"SMOKE day 1 {name}: finite {bool(torch.isfinite(p).all())}; sea level RMS against ACCESS {float(de.pow(2).mean().sqrt()) * 100:.2f} cm, on shelves (< 200 m) {float(de[joint.ht < 200].pow(2).mean().sqrt()) * 100:.2f} cm; area mean error {float((de * A).sum() / A.sum()) * 100:.3f} cm; {time.time() - t0:.0f} s", flush=True)
out = fast.window(joint, data, Loader(data, tables), d.repeat_interleave(T.MEMBERS), 1, {0}, losses, mask, area, dev, T.MEMBERS, backward=lambda l: l.backward(), parts_out=[])
gn = sum(float(p.grad.norm() ** 2) for p in step.network.parameters() if p.grad is not None) ** .5
print(f"SMOKE window: loss {float(out[0]):.4f}, ocean gradient {gn:.3g}, finite {all(torch.isfinite(p.grad).all() for p in step.network.parameters() if p.grad is not None)}; {time.time() - t0:.0f} s")
