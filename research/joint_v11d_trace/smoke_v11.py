"""v11 on CPU (2026-12-20): the stability bounds (network's SST/SSS change and column transports within the cell's
neighbourhood range, currents within neighbourhood speed + wind and the CFL limit). (1) from ACCESS-OM2 (1995-03-01)
with the v10 run's latest weights: does it still track ACCESS-OM2 as v10 did; (2) from states that blew up under v10
(v10c's Malacca hot column, the new run's Blake Plateau salt) with the weights that blew up: finite now?; (3) random
weights from ACCESS-OM2 for 60 days: finite, and the global extremes of the column means; (4) a training window's gradient"""
import os, sys, time, numpy as np, torch
torch.Tensor.pin_memory = lambda self, *a, **k: self
import full, fast; from full import T, nat, npl; from pathlib import Path
npl.WEATHER_PATH = Path("/scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt"); dev = torch.device("cpu"); torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
N_ = Path("/scratch/pawsey0364/txs156/OM2-emulator/native")
class Loader:
    def __init__(self, data, tables): self.data, self.tables, self.device = data, tables, dev
    def request(self, days): self.days = torch.as_tensor(days)
    def get(self): return T.JointLoader.finish(self, self.data.day_host(self.days))
grid, norm, step, ice, joint, losses, mask, area = full.build(dev); joint.core = joint._core; c = step.coupler
init = ({k: v.clone() for k, v in step.network.state_dict().items()}, {k: v.clone() for k, v in ice.unet.state_dict().items()})
def load(snap):
    s = torch.load(snap, map_location="cpu", weights_only=False); step.network.load_state_dict(s["network"]); ice.unet.load_state_dict(s["ice"])
def run(name, last2, eta2, ip, ic, pa, fr, day, n):
    y = int(str(np.datetime64("1970-01-01") + np.timedelta64(day, "D"))[:4]); data = full.Data(range(y, y + 1 + (n > 20)), grid, norm, dev)
    loader = Loader(data, npl.GridTables(grid, dev)); carry = None; mass = nat.RHO0 * joint.ht
    with torch.no_grad():
        for dd in range(n):
            loader.request(torch.tensor([day + dd])); D = loader.get()
            for k in range(16):
                p, inew, pn, split, fr = joint(last2, eta2, ip, ic, pa, fr, T.npl.step_inputs(D, k), carry); carry = joint.carry
                last2 = torch.cat([last2[:, 6:], p[:, :6].float()], 1); eta2 = torch.cat([eta2[:, 1:], p[:, 6:7].float()], 1); ip, ic, pa = ic, inew, pn
            sm, ss = norm.state(torch.tensor([(day + dd) * 16 + 15]))
            e = c.at_ocean(p[:, :6].float()).double()[0] * ss[0] + sm[0]; a = data.day_z(torch.tensor([day + dd]))[0].double() * ss[0] + sm[0]
            tc, sc = e[0] / (nat.CP0 * mass), e[1] / mass; speed = e[4:6].norm(dim=0)
            if dd in (0, 1, 2, 4, 9, 19, 29, 44, 59) or dd == n - 1 or not torch.isfinite(p).all():
                print(f"SMOKE {name} day {dd + 1}: finite {bool(torch.isfinite(p).all())}; RMS vs ACCESS: SST {float((e[2] - a[2]).pow(2).mean().sqrt()):.3f} C, "
                      f"column T {float((tc - a[0] / (nat.CP0 * mass)).pow(2).mean().sqrt()):.3f} C, u {float((e[4] - a[4]).pow(2).mean().sqrt()):.3f}; "
                      f"column T {float(tc.min()):.2f}..{float(tc.max()):.2f} C, S {float(sc.min()):.2f}..{float(sc.max()):.2f}, SST {float(e[2].min()):.2f}..{float(e[2].max()):.2f}, "
                      f"SSS {float(e[3].min()):.2f}..{float(e[3].max()):.2f}, top speed {float(speed.max()):.2f} m/s", flush=True)
            if not torch.isfinite(p).all(): break
day = full.day_of("1995-03-01"); data = full.Data(range(1995, 1996), grid, norm, dev); d = torch.tensor([day])
l2 = data.true_start(d, c.to_grid).last2; i2, fr, pa = data.ice_start(d, dev); e2 = data.eta_start(d, c.to_grid)
start = (l2, e2, i2[:, :18], i2[:, 18:], pa, fr)
snaps = sorted((N_ / "joint_v10_pool/snapshots").glob("epoch_*.pt")); load(snaps[-1])
run(f"ACCESS start, v10 weights {snaps[-1].stem}", *start, day, 5)
def state(f):
    q = torch.load(f, map_location="cpu", weights_only=False); return [q[k][:1].float() if k in ("last2", "eta2") else q[k][:1] for k in ("last2", "eta2", "ice_prev", "ice_cur", "parts", "frazil")]
for f, snap in ((N_ / "v10_budget_states/d11854_a682_e24_111_pre.pt", N_ / "joint_v10_pool_e/snapshots/epoch_024.pt"),
                (N_ / "v10_budget_states/d4551_a306_e13_291_pre.pt", N_ / "joint_v10_pool/snapshots/epoch_013.pt")):
    load(snap); run(f"{f.stem} (blew up under v10), {snap.parent.parent.name} {snap.stem}", *state(f), int(f.stem.split("_")[0][1:]), 15)
step.network.load_state_dict(init[0]); ice.unet.load_state_dict(init[1])
run("ACCESS start, random weights", *start, day, 60)
t = time.time()
out = fast.window(joint, data, Loader(data, npl.GridTables(grid, dev)), d.repeat_interleave(T.MEMBERS), 1, {0}, losses, mask, area, dev, T.MEMBERS, backward=lambda l: l.backward(), parts_out=[])
gn = sum(float(p.grad.norm() ** 2) for p in step.network.parameters() if p.grad is not None) ** .5
print(f"SMOKE window, random weights: loss {float(out[0]):.4f}, ocean gradient {gn:.3g}, finite {all(torch.isfinite(p.grad).all() for p in step.network.parameters() if p.grad is not None)}; {time.time() - t:.0f} s", flush=True)
