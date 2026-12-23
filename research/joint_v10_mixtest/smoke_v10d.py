"""v10d on CPU (2026-12-19): the refitted shallow SST mixing (rate of the departure from the usual gap, towards T_column + gap)
against v10's (slow rates, no gap), with v10c's epoch-24 weights, from ACCESS (1995-03-01) and from two of v10c's
days-before-a-blow-up states (Strait of Malacca 146,20 and the NW European shelf 226,273, both hot columns under a cool SST)"""
import os, sys, time, numpy as np, torch
torch.Tensor.pin_memory = lambda self, *a, **k: self
import full, fast; from full import T, nat, npl; from pathlib import Path
npl.WEATHER_PATH = Path("/scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt"); dev = torch.device("cpu"); torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
class Loader:
    def __init__(self, data, tables): self.data, self.tables, self.device = data, tables, dev
    def request(self, days): self.days = torch.as_tensor(days)
    def get(self): return T.JointLoader.finish(self, self.data.day_host(self.days))
grid, norm, step, ice, joint, losses, mask, area = full.build(dev); joint.core = joint._core; c = step.coupler
s = torch.load(T.ROOT / "native/joint_v10_pool/snapshots/epoch_024.pt", map_location="cpu", weights_only=False); step.network.load_state_dict(s["network"]); ice.unet.load_state_dict(s["ice"])
tm = np.flatnonzero(np.load("vbound/tmask.npy").ravel()); W = grid.mask.shape[1]; cell = {nm: int(np.flatnonzero(tm == j * W + i)[0]) for nm, (j, i) in {"Malacca": (146, 20), "NWEurope": (226, 273)}.items()}
sh = joint.sst_mix > 0; new = (joint.sst_mix.clone(), joint.sst_gap.clone()); old = (torch.from_numpy(np.load("vbound/sst_mix.npy")).double(), 0 * joint.sst_gap)
print("new rates (1/day):", torch.unique(new[0][sh], return_counts=True), "old:", torch.unique(old[0][old[0] > 0], return_counts=True), flush=True)
def run(name, last2, eta2, ip, ic, pa, fr, day, n):
    y = int(str(np.datetime64("1970-01-01") + np.timedelta64(day, "D"))[:4]); data = full.Data(range(y, y + 1 + (n > 20)), grid, norm, dev)
    loader = Loader(data, npl.GridTables(grid, dev)); carry = None
    with torch.no_grad():
        for dd in range(n):
            loader.request(torch.tensor([day + dd])); D = loader.get()
            for k in range(16):
                p, inew, pn, split, fr = joint(last2, eta2, ip, ic, pa, fr, T.npl.step_inputs(D, k), carry); carry = joint.carry
                last2 = torch.cat([last2[:, 6:], p[:, :6].float()], 1); eta2 = torch.cat([eta2[:, 1:], p[:, 6:7].float()], 1); ip, ic, pa = ic, inew, pn
            sm, ss = norm.state(torch.tensor([(day + dd) * 16 + 15]))
            e = c.at_ocean(p[:, :6].float()).double()[0] * ss[0] + sm[0]; a = data.day_z(torch.tensor([day + dd]))[0].double() * ss[0] + sm[0]
            tc = e[0] / (nat.CP0 * nat.RHO0 * joint.ht); ta = a[0] / (nat.CP0 * nat.RHO0 * joint.ht); err = e[2] - a[2]
            cs = "; ".join(f"{k} SST {float(e[2, m]):.2f} column {float(tc[m]):.2f} (ACCESS {float(a[2, m]):.2f}, {float(ta[m]):.2f})" for k, m in cell.items())
            print(f"SMOKE {name} day {dd + 1}: finite {bool(torch.isfinite(p).all())}; SST error RMS shallow {float(err[sh].pow(2).mean().sqrt()):.4f} C, all {float(err.pow(2).mean().sqrt()):.4f}; "
                  f"column T error RMS shallow {float((tc - ta)[sh].pow(2).mean().sqrt()):.3f} C; {cs}", flush=True)
day = full.day_of("1995-03-01"); data = full.Data(range(1995, 1996), grid, norm, dev); d = torch.tensor([day])
l2 = data.true_start(d, c.to_grid).last2; i2, fr, pa = data.ice_start(d, dev); e2 = data.eta_start(d, c.to_grid)
P = Path("/scratch/pawsey0364/txs156/OM2-emulator/native/v10_budget_states")
for nm, (rate, gap) in (("new", new), ("old", old)):
    joint.sst_mix.copy_(rate); joint.sst_gap.copy_(gap)
    run(f"ACCESS start, {nm} mixing", l2, e2, i2[:, :18], i2[:, 18:], pa, fr, day, 3)
    for f in ("d11854_a682_e24_111_pre.pt", "d9668_a464_e24_112_pre.pt"):
        q = torch.load(P / f, map_location="cpu", weights_only=False); st = [q[k][:1].float() if k in ("last2", "eta2") else q[k][:1] for k in ("last2", "eta2", "ice_prev", "ice_cur", "parts", "frazil")]
        run(f"{f[:14]}, {nm} mixing", *st, int(f[1:].split("_")[0]), 4)
joint.sst_mix.copy_(new[0]); joint.sst_gap.copy_(new[1]); t = time.time()
out = fast.window(joint, data, Loader(data, npl.GridTables(grid, dev)), d.repeat_interleave(T.MEMBERS), 1, {0}, losses, mask, area, dev, T.MEMBERS, backward=lambda l: l.backward(), parts_out=[])
gn = sum(float(p.grad.norm() ** 2) for p in step.network.parameters() if p.grad is not None) ** .5
print(f"SMOKE ACCESS window: loss {float(out[0]):.4f}, ocean gradient {gn:.3g}, finite {all(torch.isfinite(p.grad).all() for p in step.network.parameters() if p.grad is not None)}; {time.time() - t:.0f} s", flush=True)
