"""(1) which river handling covers the failing cells: the SSS river mixing (joint.river) and the columns' river-mouth
term (step.mouth), their depths; (2) the column-heat budget at CELLS, day by day, from a drifted pool state (POOL_STATE,
weights SNAP): each step's change split into the surface fluxes (with frazil), the climatology part of the prescribed
term, the river-mouth part, the global correction, the network's transport before and after the freezing bound;
summed over the day, GJ/m2; against ACCESS-OM2's column heat and the cell's seasonal normal"""
import os, sys, numpy as np, torch
torch.Tensor.pin_memory = lambda self, *a, **k: self
import full, fast; from full import T, nat, npl; from pathlib import Path
npl.WEATHER_PATH = Path("/scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt"); dev = torch.device("cpu"); torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
class Loader:
    def __init__(self, data, tables): self.data, self.tables, self.device = data, tables, dev
    def request(self, days): self.days = torch.as_tensor(days)
    def get(self): return T.JointLoader.finish(self, self.data.day_host(self.days))
grid, norm, step, ice, joint, losses, mask, area = full.build(dev); joint.core = joint._core; c = step.coupler
tm = np.flatnonzero(np.load("vbound/tmask.npy").ravel()); W = grid.mask.shape[1]
idx = lambda j, i: int(np.flatnonzero(tm == j * W + i)[0])
mouth = step.mouth.flatten() if step.mouth.dim() else step.mouth
print(f"(1) river cells (SSS mixing) {int(joint.river.sum())}, river-mouth cells (columns) {int((step.mouth > 0).sum())}", flush=True)
for j, i in ((165, 26), (166, 26), (165, 25), (164, 26), (299, 20), (298, 337), (129, 235), (258, 141), (260, 131), (261, 52)):
    if not (tm == j * W + i).any():
        print(f"   ({j},{i}) land"); continue
    n = idx(j, i)
    print(f"   ({j},{i}) {float(grid.latitude[j]):.1f}N: SSS river mixing {int(joint.river[n])}, columns' river-mouth term {float(step.mouth.flatten(0, -2)[..., n].max()) if step.mouth.dim() > 1 else float(mouth[n]):.2f}, depth {float(joint.ht[n]):.0f} m", flush=True)
s = torch.load(os.environ["SNAP"], map_location="cpu", weights_only=False); step.network.load_state_dict(s["network"]); ice.unet.load_state_dict(s["ice"])
q = torch.load(os.environ["POOL_STATE"], map_location="cpu", weights_only=False)
date = int(Path(os.environ["POOL_STATE"]).stem.split("_")[0][1:]); age = int(Path(os.environ["POOL_STATE"]).stem.split("_")[1][1:])
y = int(str(np.datetime64("1970-01-01") + np.timedelta64(date, "D"))[:4])
data = full.Data(range(y, min(y + 2, 2004)), grid, norm, dev); loader = Loader(data, npl.GridTables(grid, dev))
cells = [idx(*map(int, x.split(","))) for x in os.environ.get("CELLS", "165,26;166,26").split(";")]
last2, eta2, ip, ic, pa, fr = (q[k][:1].float() if k in ("last2", "eta2") else q[k][:1] for k in ("last2", "eta2", "ice_prev", "ice_cur", "parts", "frazil"))
bag = []; carry = None; d = torch.tensor([date]); G = 1e-9
def prof(frame, event, arg):
    if event == "return" and frame.f_code.co_name == "_ocean":
        b = frame.f_locals; S_ = nat.STEP_SECONDS
        raw = c.at_ocean(step.faces(b["output"][:, nat.COLUMNS], b["output"][:, nat.FACES], c.to_grid(b["cell_scale"]))) / b["area"]
        lim = c.at_ocean(b["transported"]) / b["area"]
        clim = (b["mean"] - b["mean_before"] - S_ * b["flux_mean"])
        mo = -S_ * (b["col_fluxes"].double() - b["flux_mean"]) * step.mouth
        pre = b["prescribed"]
        corr = pre - clim - mo
        bag.append(torch.stack([b["before"][0, 0], S_ * b["col_fluxes"][0, 0].double(), clim[0, 0], mo[0, 0], corr[0, 0], raw[0, 0], lim[0, 0],
                                b["column"][0, 0], b["lowest_heat"][0], b["mean"][0, 0], b["base"][0, 0]])[:, cells])
print(f"(2) from {os.environ['POOL_STATE']} (day {age} of its run), weights {os.environ['SNAP']}; GJ/m2 a day", flush=True)
with torch.no_grad():
    for day in range(int(os.environ.get("DAYS", 14))):
        loader.request(d + day); D = loader.get(); bag.clear(); sys.setprofile(prof)
        for k in range(16):
            p, inew, pn, split, fr = joint(last2, eta2, ip, ic, pa, fr, T.npl.step_inputs(D, k), carry); carry = joint.carry
            last2 = torch.cat([last2[:, 6:], p[:, :6].float()], 1); eta2 = torch.cat([eta2[:, 1:], p[:, 6:7].float()], 1); ip, ic, pa = ic, inew, pn
        sys.setprofile(None)
        r = torch.stack(bag)                                           # (16, 11, cells)
        sm, ss = norm.state(torch.tensor([(date + day) * 16 + 8]))
        acc = data.day_z(d + day)[0, 0].double() * ss[0, 0] + sm[0, 0]
        for q_, n in enumerate(cells):
            x = r[:, :, q_]; tot = lambda k: float(x[:, k].sum()) * G
            print(f"day {age + day + 1} ({tm[n] // W},{tm[n] % W}): column {float(x[0, 0]) * G:.3f} -> {float(x[-1, 7]) * G:.3f} (ACCESS {float(acc[n]) * G:.3f}, normal {float(x[-1, 9]) * G:.3f}, freezing floor {float(x[-1, 8]) * G:.3f}) | "
                  f"surface fluxes {tot(1):+.4f}, climatology {tot(2):+.4f}, river mouth {tot(3):+.4f}, global correction {tot(4):+.4f}, network {tot(5):+.4f} -> after the bound {tot(6):+.4f}", flush=True)
        if not torch.isfinite(p).all(): print("non-finite"); break
