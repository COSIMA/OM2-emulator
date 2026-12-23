"""v10 on CPU: the shallow SST mixing (2026-12-18) on and off; earlier: the column frazil floor. From ACCESS-OM2's state (1995-03-01, 1 day) and from v9's Mekong cold-trap pool state
(2 days): how many cells the floor lifts each step and by how much, the Mekong cell's column against its floor, and a
1-day pool window's loss and gradient (the step still trains)"""
import os, sys, time, numpy as np, torch
torch.Tensor.pin_memory = lambda self, *a, **k: self
import full, fast; from full import T, nat, npl; from pathlib import Path
npl.WEATHER_PATH = Path("/scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt"); dev = torch.device("cpu"); torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
class Loader:
    def __init__(self, data, tables): self.data, self.tables, self.device = data, tables, dev
    def request(self, days): self.days = torch.as_tensor(days)
    def get(self): return T.JointLoader.finish(self, self.data.day_host(self.days))
grid, norm, step, ice, joint, losses, mask, area = full.build(dev); joint.core = joint._core; c = step.coupler
s = torch.load(T.ROOT / "native/joint_v9_pool/snapshots/epoch_009.pt", map_location="cpu", weights_only=False); step.network.load_state_dict(s["network"]); ice.unet.load_state_dict(s["ice"])
tm = np.flatnonzero(np.load("vbound/tmask.npy").ravel()); W = grid.mask.shape[1]; mek = int(np.flatnonzero(tm == 165 * W + 26)[0])
sh = torch.from_numpy(np.load("vbound/sst_mix.npy") > 0); mix0 = joint.sst_mix.clone()
def run(name, last2, eta2, ip, ic, pa, fr, day, n):
    data = full.Data(range(int(str(np.datetime64("1970-01-01") + np.timedelta64(day, "D"))[:4]), int(str(np.datetime64("1970-01-01") + np.timedelta64(day, "D"))[:4]) + 1), grid, norm, dev)
    loader = Loader(data, npl.GridTables(grid, dev)); carry = None
    with torch.no_grad():
        for dd in range(n):
            loader.request(torch.tensor([day + dd])); D = loader.get()
            for k in range(16):
                p, inew, pn, split, fr = joint(last2, eta2, ip, ic, pa, fr, T.npl.step_inputs(D, k), carry); carry = joint.carry
                last2 = torch.cat([last2[:, 6:], p[:, :6].float()], 1); eta2 = torch.cat([eta2[:, 1:], p[:, 6:7].float()], 1); ip, ic, pa = ic, inew, pn
            sm, ss = norm.state(torch.tensor([(day + dd) * 16 + 15]))
            e = c.at_ocean(p[:, :6].float()).double()[0] * ss[0] + sm[0]; a = data.day_z(torch.tensor([day + dd]))[0].double() * ss[0] + sm[0]
            tc = e[0] / (nat.CP0 * nat.RHO0 * joint.ht); err = (e[2] - a[2])
            print(f"SMOKE {name} day {dd + 1}: finite {bool(torch.isfinite(p).all())}; SST error vs ACCESS, RMS shallow (<=50 m) {float(err[sh].pow(2).mean().sqrt()):.4f} C, all {float(err.pow(2).mean().sqrt()):.4f} C; "
                  f"|SST - T_column| shallow median {float((e[2] - tc)[sh].abs().median()):.3f} C; Mekong SST {float(e[2, mek]):.2f} (ACCESS {float(a[2, mek]):.2f}), column {float(tc[mek]):.2f} C", flush=True)
day = full.day_of("1995-03-01"); data = full.Data(range(1995, 1996), grid, norm, dev); d = torch.tensor([day])
l2 = data.true_start(d, c.to_grid).last2; i2, fr, pa = data.ice_start(d, dev); e2 = data.eta_start(d, c.to_grid)
print("rates (1/day) by cell count:", torch.unique(mix0[mix0 > 0], return_counts=True), flush=True)
for on in (True, False):
    joint.sst_mix.copy_(mix0 if on else 0 * mix0)
    run(f"ACCESS start, mixing {'on' if on else 'off'}", l2, e2, i2[:, :18], i2[:, 18:], pa, fr, day, 2)
    q = torch.load(T.ROOT / "native/v9_push_states/d6549_a170_e9_9.pt", map_location="cpu", weights_only=False)
    st = [q[k][:1].float() if k in ("last2", "eta2") else q[k][:1] for k in ("last2", "eta2", "ice_prev", "ice_cur", "parts", "frazil")]
    run(f"Mekong pool state, mixing {'on' if on else 'off'}", *st, 6549, 2)
joint.sst_mix.copy_(mix0); t = time.time(); g = []
out = fast.window(joint, data, Loader(data, npl.GridTables(grid, dev)), d.repeat_interleave(T.MEMBERS), 1, {0}, losses, mask, area, dev, T.MEMBERS, backward=lambda l: l.backward(), parts_out=g)
gn = sum(float(p.grad.norm() ** 2) for p in step.network.parameters() if p.grad is not None) ** .5
print(f"SMOKE ACCESS window: loss {float(out[0]):.4f}, ocean gradient {gn:.3g}, finite {all(torch.isfinite(p.grad).all() for p in step.network.parameters() if p.grad is not None)}; {time.time() - t:.0f} s", flush=True)
