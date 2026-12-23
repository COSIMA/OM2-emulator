"""at Taymyr (299,20) on v10 pool state d7297_a110_e11_196 (the trace that ran away on u): each field's z and how far
beyond its 1970-2003 range (in ranges, as the large-error loss sees it), emulator and ACCESS, days 111-113"""
import os, sys, numpy as np, torch
R = "/scratch/pawsey0364/txs156/OM2-emulator/"; sys.path.insert(0, R + "research/joint_v10"); os.chdir(R + "research/joint_v10")
torch.Tensor.pin_memory = lambda self, *a, **k: self
import full; from full import T, nat, npl; from pathlib import Path
npl.WEATHER_PATH = Path(R + "cache/coupler_weather_all_v1.pt"); dev = torch.device("cpu")
class Loader:
    def __init__(self, data, tables): self.data, self.tables, self.device = data, tables, dev
    def request(self, days): self.days = torch.as_tensor(days)
    def get(self): return T.JointLoader.finish(self, self.data.day_host(self.days))
grid, norm, step, ice, joint, *_ = full.build(dev); joint.core = joint._core; c = step.coupler
tm = np.flatnonzero(np.load("vbound/tmask.npy").ravel()); W = grid.mask.shape[1]
cells = [(299, 20), (298, 337), (107, 61)]
idx = [int(np.flatnonzero(tm == j * W + i)[0]) for j, i in cells]
span = torch.load(nat.NATIVE_CACHE / "ugrid" / "cell_range_v7.pt", weights_only=False); lo, hi = span["lo"].double(), span["hi"].double(); wd = (hi - lo).clamp(min=1.0)
s = torch.load(R + "native/joint_v10_pool_a/snapshots/epoch_011.pt", map_location="cpu", weights_only=False); step.network.load_state_dict(s["network"]); ice.unet.load_state_dict(s["ice"])
q = torch.load(R + "native/v10_budget_states/d7297_a110_e11_196.pt", map_location="cpu", weights_only=False)
last2, eta2, ip, ic, pa, fr = (q[k][:1].float() if k in ("last2", "eta2") else q[k][:1] for k in ("last2", "eta2", "ice_prev", "ice_cur", "parts", "frazil"))
date = 7297; data = full.Data(range(1989, 1991), grid, norm, dev); loader = Loader(data, npl.GridTables(grid, dev)); carry = None
names = "heat salt SST SSS u v eta".split()
for (j, i), n in zip(cells, idx):
    print(f"cell ({j},{i}) range in z: " + ", ".join(f"{names[v]} [{float(lo[v, n]):.2f}, {float(hi[v, n]):.2f}]" for v in range(7)), flush=True)
with torch.no_grad():
    for day in range(3):
        loader.request(torch.tensor([date + day])); D = loader.get()
        for k in range(16):
            p, inew, pn, split, fr = joint(last2, eta2, ip, ic, pa, fr, T.npl.step_inputs(D, k), carry); carry = joint.carry
            last2 = torch.cat([last2[:, 6:], p[:, :6].float()], 1); eta2 = torch.cat([eta2[:, 1:], p[:, 6:7].float()], 1); ip, ic, pa = ic, inew, pn
        z = c.at_ocean(p[:, :7].float())[0].double(); za = data.day_z(torch.tensor([date + day]))[0].double()
        sm, ss = norm.state(torch.tensor([(date + day) * 16 + 15]))
        for (j, i), n in zip(cells, idx):
            ex = torch.maximum(lo[:, n] - z[:, n], z[:, n] - hi[:, n]) / wd[:, n]
            print(f"day {111 + day} ({j},{i}): " + "; ".join(f"{names[v]} z {float(z[v, n]):.2f} (ACCESS {float(za[v, n]):.2f}) beyond {float(ex[v]):+.2f}" for v in range(6))
                  + f" | std SST {float(ss[0, 2, n]):.3f} C, u {float(ss[0, 4, n]):.4f} v {float(ss[0, 5, n]):.4f} m/s; SST mean {float(sm[0, 2, n]):.2f} std {float(ss[0, 2, n]):.3f} C", flush=True)
