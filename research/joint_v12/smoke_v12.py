"""v12 on CPU (2026-12-21): the bottom drag. Its size on ACCESS-OM2's own currents; a day's rollout with epoch-12 weights
with and without it; how a 3 m/s current in the worst cells decays; a one-day training window's gradient"""
import os, time, numpy as np, torch
torch.Tensor.pin_memory = lambda self, *a, **k: self
import full, fast; from full import T, nat, npl; from pathlib import Path
npl.WEATHER_PATH = Path("/scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt"); dev = torch.device("cpu"); torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
class Loader:
    def __init__(self, data, tables): self.data, self.tables, self.device = data, tables, dev
    def request(self, days): self.days = torch.as_tensor(days)
    def get(self): return T.JointLoader.finish(self, self.data.day_host(self.days))
t0 = time.time(); grid, norm, step, ice, joint, losses, mask, area = full.build(dev); joint.core = joint._core; c = step.coupler
k0 = joint.drag_over_depth.clone(); wet = joint.umask > 0; W = grid.mask.shape[1]; cells = {int(q): n for n, q in enumerate(grid.ocean_cells)}
D90 = torch.load(nat.NATIVE_CACHE / "ugrid" / "trainu_1990.pt", weights_only=False, mmap=True)["daily"][::15, 4:6].double()
f = 1 - 1 / (1 + nat.STEP_SECONDS * k0 * torch.sqrt((D90 ** 2).sum(1) + fast.U_RESIDUAL ** 2))
print("SMOKE drag's cut of ACCESS's currents a step, %% (median, 90th, 99th, max over wet corners): %s" % [round(100 * float(f[:, wet].flatten().quantile(q) if False else np.quantile(f[:, wet].numpy(), q)), 3) for q in (.5, .9, .99, 1)])
for j, i in ((258, 72), (286, 38), (241, 117), (232, 185), (273, 40), (249, 105), (255, 89), (287, 36), (107, 61)):
    n = cells[j * W + i]; u, path = 3.0, []
    for s in range(16):
        u = u / (1 + nat.STEP_SECONDS * float(k0[n]) * (u * u + fast.U_RESIDUAL ** 2) ** .5); path.append(u)
    print(f"SMOKE cell ({j},{i}) wet {bool(wet[n])}: Cd/depth {float(k0[n]):.2e} 1/m; 3 m/s -> {path[0]:.2f} after 1.5 h, {path[3]:.2f} after 6 h, {path[-1]:.3f} after a day; cut of ACCESS's own {100 * float(f[:, n].mean()):.1f}% a step", flush=True)
s = torch.load("/scratch/pawsey0364/txs156/OM2-emulator/native/joint_v11i_bare/snapshots/epoch_012.pt", map_location="cpu", weights_only=False)
step.network.load_state_dict(s["network"]); ice.unet.load_state_dict(s["ice"])
day = full.day_of("1995-03-01"); data = full.Data(range(1995, 1996), grid, norm, dev); d = torch.tensor([day]); tables = npl.GridTables(grid, dev)
sm, ss = norm.state(torch.tensor([day * 16 + 15])); acc = data.day_z(d)[0].double() * ss[0] + sm[0]; shallow = wet & (joint.ht < 40)
for name, k in (("without drag", k0 * 0), ("with drag", k0)):
    joint.drag_over_depth.copy_(k); torch.manual_seed(0); joint.carry = None
    last2 = data.true_start(d, c.to_grid).last2; l2, fr, pa = data.ice_start(d, dev); ip, ic = l2[:, :18], l2[:, 18:]; eta2 = data.eta_start(d, c.to_grid)
    ld = Loader(data, tables); ld.request(d); di = ld.get(); carry = None; tot = 0
    with torch.no_grad():
        for q in range(16):
            p, inew, pa, _, fr = joint(last2, eta2, ip, ic, pa, fr, npl.step_inputs(di, q), carry); carry = joint.carry
            last2 = torch.cat([last2[:, 6:], p[:, :6].float()], 1); eta2 = torch.cat([eta2[:, 1:], p[:, 6:7].float()], 1); ip, ic = ic, inew; tot = tot + c.at_ocean(p[:, :6].float()).double()[0] / 16
    e = tot * ss[0] + sm[0]; r = lambda v, w: float((e[v] - acc[v])[w].pow(2).mean().sqrt())
    print(f"SMOKE day 1 {name}: finite {bool(torch.isfinite(p).all())}; RMS against ACCESS u {r(4, wet):.4f}, v {r(5, wet):.4f} m/s; in < 40 m u {r(4, shallow):.4f}, v {r(5, shallow):.4f}; SST {r(2, slice(None)):.4f} C; top speed {float(e[4:6].norm(dim=0).max()):.2f}; {time.time() - t0:.0f} s", flush=True)
out = fast.window(joint, data, Loader(data, tables), d.repeat_interleave(T.MEMBERS), 1, {0}, losses, mask, area, dev, T.MEMBERS, backward=lambda l: l.backward(), parts_out=[])
gn = sum(float(p.grad.norm() ** 2) for p in step.network.parameters() if p.grad is not None) ** .5
print(f"SMOKE window: loss {float(out[0]):.4f}, ocean gradient {gn:.3g}, finite {all(torch.isfinite(p.grad).all() for p in step.network.parameters() if p.grad is not None)}; {time.time() - t0:.0f} s")
