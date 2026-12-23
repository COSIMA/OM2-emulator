"""budget at the Lena delta cells, from the free run's day 330: freshwater, salt, heat into the top cell by source; ice by source"""
import numpy as np, torch
torch.Tensor.pin_memory = lambda self, *a, **k: self
import full; from full import T, nat, npl, icep, fast; from pathlib import Path
npl.WEATHER_PATH = Path("/scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt"); dev = torch.device("cpu"); torch.manual_seed(0)
grid, norm, step, ice, joint, losses, mask, area = full.build(dev); joint.core = joint._core; c = joint.step.coupler
class L:
    device = dev; tables = npl.GridTables(grid, dev)
    def __init__(self, d): self.data = d
    def get(self, d): return T.JointLoader.finish(self, self.data.day_host(d))
R = T.ROOT / "native/joint_v5_free_epoch_015r"; s = torch.load(R / "best.pt", map_location="cpu", weights_only=False); step.network.load_state_dict(s["network"]); ice.unet.load_state_dict(s["ice"])
data = full.Data(range(2005, 2007), grid, norm, dev); loader = L(data); st = torch.load(R / "state_test_330.pt", map_location="cpu", weights_only=False)
last2, eta2, ip, ic, parts, fr = st["last2"], st["eta2"], st["ice_prev"], st["ice_cur"], st["parts"], st["frazil"]; d0 = full.day_of("2005-02-01") + st["day"]; carry = None
cellno = {n: int(np.flatnonzero(grid.ocean_cells == j * 360 + i)[0]) for n, (j, i) in {"261,52": (261, 52), "261,53": (261, 53), "262,51": (262, 51), "262,52": (262, 52)}.items()}; ks = list(cellno.values())
depth = torch.load(nat.SURFACE_DEPTH_PATH, weights_only=False)["h"]; print("h at the cells, Jan / Jul:", {n: (round(float(depth[0][k]), 1), round(float(depth[6][k]), 1)) for n, k in cellno.items()}, "range", nat.SURFACE_DEPTH_RANGE, "water depth", joint.core.ht[ks].tolist() if hasattr(joint.core, "ht") else "")
log = {}
fj = next(m for m in joint.modules() if isinstance(m, fast.FastJoint)) if any(isinstance(m, fast.FastJoint) for m in joint.modules()) else joint.core
orig = fj._ice; origo = fj._ocean; G = icep
def _ice(prev, cur, atm, ocean, *a):
    out = orig(prev, cur, atm, ocean, *a); log["ice"] = (cur[0][:, ks].double().clone(), out[0][0][:, ks].double().clone(), out[1][0][:, ks].double().clone(), ocean[0][:, ks].double().clone()); return out
def _ocean(*a, **k):
    log["flux"] = a[4][0][:, ks].double().clone(); log["mean"] = a[11][0][:, ks].double().clone() if a[11].dim() == 3 else None; return origo(*a, **k)
fj._ice, fj._ocean = _ice, _ocean; acc = None
with torch.no_grad():
    for n in range(33):
        di = loader.get(torch.tensor([d0 + n])); F = []; V = []
        for k in range(16):
            inp = npl.step_inputs(di, k); pp = parts
            pred, inew, parts, _, fr = joint(last2, eta2, ip, ic, parts, fr, inp, carry); carry = joint.carry
            V.append(torch.stack([log["ice"][1][icep.V].sum(0) - log["ice"][0][icep.V].sum(0), log["flux"][1], log["ice"][2][0], inp["rest"][0, 1][ks].double(), log["flux"][0], log["ice"][2][2], inp["rest"][0, 0][ks].double(), log["ice"][3][4], log["flux"][4]]))
            last2 = torch.cat([last2[:, 6:], pred[:, :6].float()], 1); eta2 = torch.cat([eta2[:, 1:], pred[:, 6:7].float()], 1); ip, ic = ic, inew
        p = c.physical(c.at_ocean(pred[:, :6].float()).double(), inp["steps"])[0][:, ks]; V = torch.stack(V)
        if n % 3 == 0 or n > 26:
            for q, nm in enumerate(cellno):
                v = V[:, :, q]; d = 86400.0
                print(f"day {st['day'] + n + 1} {nm}: SSS {p[3, q]:.1f} SST {p[2, q]:.2f} column salt {p[1, q]:.3g} u {p[4, q]:.2f} v {p[5, q]:.2f} ice area {ic[0, icep.A][:, ks[q]].sum():.2f} vol {ic[0, icep.V][:, ks[q]].sum():.2f} m ({v[:, 0].sum():+.3f} m/day) | water kg/m2/day: total {v[:, 1].mean() * d:+.2f}, from ice {v[:, 2].mean() * d:+.2f}, prescribed {v[:, 3].mean() * d:+.2f} | heat W/m2: total {v[:, 4].mean():+.0f}, from ice {v[:, 5].mean():+.0f}, prescribed {v[:, 6].mean():+.0f}, frazil/melt sent to ice {v[:, 7].mean():+.0f} | salt flux {v[:, 8].mean() * d:+.2f}", flush=True)
