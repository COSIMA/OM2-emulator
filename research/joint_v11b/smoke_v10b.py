"""v10 on CPU: the column frazil floor. From ACCESS-OM2's state (1995-03-01, 1 day) and from v9's Mekong cold-trap pool state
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
rows = []
def prof(frame, event, arg):
    if event == "return" and frame.f_code.co_name == "_ocean":
        b = frame.f_locals; sh = b["short"][0]
        if len(rows) < 2 and float(sh.max()) > 1e8:
            for n in sh.topk(5).indices.tolist():
                print(f"   lift {float(sh[n]) * 1e-9:.4g} GJ/m2 at ({tm[n] // W},{tm[n] % W}) depth {float(joint.ht[n]):.0f}: before {float(b['before'][0, 0, n]) * 1e-9:.4g}, fluxes {float(b['col_fluxes'][0, 0, n]) * 5400e-9:.4g}, prescribed {float(b['prescribed'][0, 0, n]) * 1e-9:.4g}, transport {float((b['column'][0, 0, n] - sh[n] - b['base'][0, 0, n])) * 1e-9:.4g}, floor {float(b['lowest_heat'][0, n]) * 1e-9:.4g}, salt {float(b['base'][0, 1, n]):.4g}, frazil before {float(b['frazil'][0, n] - sh[n] / 5400):.4g} W/m2", flush=True)
        rows.append((int((sh > 0).sum()), float(sh.max()) * 1e-9, float(b["column"][0, 0, mek]) * 1e-9, float(b["lowest_heat"][0, mek]) * 1e-9, float(sh[mek]) * 1e-9))
def run(name, last2, eta2, ip, ic, pa, fr, day, n):
    global rows
    data = full.Data(range(int(str(np.datetime64("1970-01-01") + np.timedelta64(day, "D"))[:4]), int(str(np.datetime64("1970-01-01") + np.timedelta64(day, "D"))[:4]) + 1), grid, norm, dev)
    loader = Loader(data, npl.GridTables(grid, dev)); carry = None
    with torch.no_grad():
        for dd in range(n):
            loader.request(torch.tensor([day + dd])); D = loader.get(); rows = []; sys.setprofile(prof)
            for k in range(16):
                p, inew, pn, split, fr = joint(last2, eta2, ip, ic, pa, fr, T.npl.step_inputs(D, k), carry); carry = joint.carry
                last2 = torch.cat([last2[:, 6:], p[:, :6].float()], 1); eta2 = torch.cat([eta2[:, 1:], p[:, 6:7].float()], 1); ip, ic, pa = ic, inew, pn
            sys.setprofile(None)
            print(f"SMOKE {name} day {dd + 1}: cells lifted per step {[r[0] for r in rows]}; largest lift {max(r[1] for r in rows):.4f} GJ/m2; Mekong column {rows[0][2]:.3f} -> {rows[-1][2]:.3f} (floor {rows[-1][3]:.3f}), lifted {sum(r[4] for r in rows):.4f} GJ/m2 in the day", flush=True)
    return data, loader
day = full.day_of("1995-03-01"); data = full.Data(range(1995, 1996), grid, norm, dev); d = torch.tensor([day])
l2 = data.true_start(d, c.to_grid).last2; i2, fr, pa = data.ice_start(d, dev); e2 = data.eta_start(d, c.to_grid)

q = torch.load(T.ROOT / "native/v9_push_states/d6549_a170_e9_9.pt", map_location="cpu", weights_only=False)
st = [q[k][:1].float() if k in ("last2", "eta2") else q[k][:1] for k in ("last2", "eta2", "ice_prev", "ice_cur", "parts", "frazil")]
data2, loader2 = run("Mekong pool state", *st, 6549, 1); sys.exit()
start = {k: q[k].repeat_interleave(T.MEMBERS, 0) for k in ("last2", "eta2", "ice_prev", "ice_cur", "parts", "frazil")}
t = time.time(); g = []
out = fast.window(joint, data2, loader2, torch.tensor([6549]).repeat_interleave(T.MEMBERS), 1, {0}, losses, mask, area, dev, T.MEMBERS, backward=lambda l: l.backward(), start=start, pool=True, parts_out=g)
gn = sum(float(p.grad.norm() ** 2) for p in step.network.parameters() if p.grad is not None) ** .5
print(f"SMOKE pool window: loss {float(out[0]):.4f}, ocean gradient {gn:.3g}, finite {all(torch.isfinite(p.grad).all() for p in step.network.parameters() if p.grad is not None)}; {time.time() - t:.0f} s", flush=True)
