"""v14 on CPU (2026-12-21): MOM's sea-level smoothing: how a 3 m bump in the cells that failed decays, the volume, a day's rollout with and without it, a training window's gradient"""
import os, sys, time, numpy as np, torch
torch.Tensor.pin_memory = lambda self, *a, **k: self
import full, fast; from full import T, nat, npl; from pathlib import Path
npl.WEATHER_PATH = Path("/scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt"); dev = torch.device("cpu"); torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
class Loader:
    def __init__(self, data, tables): self.data, self.tables, self.device = data, tables, dev
    def request(self, days): self.days = torch.as_tensor(days)
    def get(self): return T.JointLoader.finish(self, self.data.day_host(self.days))
t0 = time.time(); grid, norm, step, ice, joint, losses, mask, area = full.build(dev); joint.core = joint._core; c = step.coupler
A = c.cell_area.double(); CASE, WIN = sys.argv[1], len(sys.argv) > 2
s = torch.load("/scratch/pawsey0364/txs156/OM2-emulator/native/joint_v12_pool/snapshots/epoch_014.pt", map_location="cpu", weights_only=False)
step.network.load_state_dict(s["network"]); ice.unet.load_state_dict(s["ice"])
import re
P = "/scratch/pawsey0364/txs156/OM2-emulator/native/joint_v14_test/pool/"; f = sys.argv[1]; day = int(f[1:].split("_")[0]); y = int(nat.step_year(np.array([day * 16]))[0]); data = full.Data(range(y, y + 1), grid, norm, dev); tables = npl.GridTables(grid, dev)
st = torch.load(P + f, map_location="cpu", weights_only=False); joint.fast = tuple(x[None].double() for x in st["fast"]); last2, eta2, ip, ic, pa, fr = (st[k] for k in ("last2", "eta2", "ice_prev", "ice_cur", "parts", "frazil")); joint.carry = carry = None; torch.manual_seed(int(sys.argv[2]))
core0 = joint.core; seen = {}
def core(*a):
    o = core0(*a); seen["moved"], seen["tau"], seen["flux"] = o[7], o[8], o[2]; return o
if len(sys.argv) > 3 and sys.argv[3] != "x": fast.ICE_LAYER = float(sys.argv[3])
if len(sys.argv) > 3 and sys.argv[3] == "x": joint.ice_at_corner = lambda x: c.at_ocean(x.new_zeros(1, 1, *grid.mask.shape))[:, 0].double()      # without the ice's friction
joint.core = core; ld = Loader(data, tables); lab = lambda q: "(%d,%d)" % divmod(int(grid.ocean_cells[q]), 360); wh = lambda x: f"{float(x.abs().max()):.3g}@{lab(int(x.abs().argmax()))}"
with torch.no_grad():
    for D in range(2):
        ld.request(torch.tensor([day + D])); di = ld.get()
        for q in range(16):
            p, inew, pa, _, fr = joint(last2, eta2, ip, ic, pa, fr, npl.step_inputs(di, q), carry); carry = joint.carry
            last2 = torch.cat([last2[:, 6:], p[:, :6].float()], 1); eta2 = torch.cat([eta2[:, 1:], p[:, 6:7].float()], 1); ip, ic = ic, inew
            sm, ss = norm.state(torch.tensor([(day + D) * 16 + q])); uv = c.at_ocean(p[:, 4:6].float())[0].double() * ss[0, 4:6] + sm[0, 4:6]; em, es = joint.eta_norm.stats(torch.tensor([(day + D) * 16 + q])); e = c.at_ocean(p[:, 6:7].float())[0, 0].double() * es[0]
            b, U, V = (c.at_ocean(x[:, None])[0, 0] for x in joint.fast); hu = joint.baro.rhoh.view(-1)[torch.as_tensor(np.asarray(grid.ocean_cells))]
            if D or q % 4 == 3: print(f"REPLAY {sys.argv[3] if len(sys.argv) > 3 else 'friction'} {f[:14]} s{sys.argv[2]} day {D} step {q}: eta' {wh(e)} fast {wh(b)} depth-mean {wh((U ** 2 + V ** 2).sqrt() / hu)} m/s surface {wh(uv.norm(dim=0))} m/s tau' {wh(seen['tau'][0].norm(dim=0))} N/m2 moved {wh(seen['moved'][0])} m ice speed {wh(inew[0, 16:18].norm(dim=0))} SSS {wh(c.at_ocean(p[:, 3:4].float())[0, 0])}", flush=True)
