"""old (fast_old) and new surface water terms. python check_water.py old|new truth : one day from ACCESS-OM2's states with networks that
answer nothing: SST, SSS errors at the day's end; ... blow : epoch 13 carried on 40 days from the free run's day 90"""
import sys, importlib
which, what = sys.argv[1:3]
if which == "old": sys.modules["fast"] = importlib.import_module("fast_old")
import numpy as np, torch
torch.Tensor.pin_memory = lambda self, *a, **k: self
import full; from full import T, nat, npl, icep, fast; from pathlib import Path
npl.WEATHER_PATH = Path("/scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt"); dev = torch.device("cpu"); torch.manual_seed(0)
grid, norm, step, ice, joint, losses, mask, area = full.build(dev); joint.core = joint._core; c = joint.step.coupler; print(which, fast.__name__, fast.__file__)
class L:
    device = dev; tables = npl.GridTables(grid, dev)
    def __init__(self, d): self.data = d
    def get(self, d): return T.JointLoader.finish(self, self.data.day_host(d))
pos = {"Congo": (117, 292), "Amazon": (138, 230), "Amazon plume": (138, 233)}; cell = {k: int(np.flatnonzero(grid.ocean_cells == j * 360 + i)[0]) for k, (j, i) in pos.items()}
def roll(last2, eta2, ip, ic, parts, fr, di, carry=None):
    for k in range(16):
        inp = npl.step_inputs(di, k); pred, inew, parts, _, fr = joint(last2, eta2, ip, ic, parts, fr, inp, carry); carry = joint.carry
        last2 = torch.cat([last2[:, 6:], pred[:, :6].float()], 1); eta2 = torch.cat([eta2[:, 1:], pred[:, 6:7].float()], 1); ip, ic = ic, inew
    return last2, eta2, ip, ic, parts, fr, c.physical(c.at_ocean(pred[:, :6].float()).double(), inp["steps"])
with torch.no_grad():
    if what == "truth":
        data = full.Data(range(2004, 2006), grid, norm, dev); loader = L(data); mouth = joint.step.mouth.numpy() > 0; wet = None; acc = {}
        for t in ("2005-01-15", "2005-03-10", "2005-05-05", "2005-07-01", "2005-08-25", "2005-10-20"):
            d = torch.tensor([full.day_of(t)]); last2 = data.true_start(d, c.to_grid).last2; l2, fr, parts = data.ice_start(d, dev)
            out = roll(last2, data.eta_start(d, c.to_grid), l2[:, :18], l2[:, 18:], parts, fr, loader.get(d))[-1][0].numpy()
            end = c.physical(c.at_ocean(data.true_start(d + 1, c.to_grid).last2[:, 6:]).double(), d * 16 + 15)[0].numpy()
            rain = (loader.get(d)["rest"][0, :, 1].float().mean(0).abs().numpy())
            for nm, g in (("all", np.ones(len(mouth), bool)), ("river mouths", mouth), ("elsewhere", ~mouth)):
                for v, q in ((2, "SST"), (3, "SSS")): acc.setdefault((nm, q), []).append(((out[v] - end[v])[g] ** 2).mean())
        print(which, "; ".join(f"{q} {nm} {np.sqrt(np.mean(v)):.4f}" for (nm, q), v in acc.items()))
    else:
        s = torch.load(T.ROOT / "native/joint_v5/snapshots/epoch_013.pt", map_location="cpu", weights_only=False); step.network.load_state_dict(s["network"]); ice.unet.load_state_dict(s["ice"])
        data = full.Data(range(2005, 2006), grid, norm, dev); loader = L(data); st = torch.load(T.ROOT / "native/joint_v5_free_epoch_013/state_test_90.pt", map_location="cpu", weights_only=False)
        x = (st["last2"], st["eta2"], st["ice_prev"], st["ice_cur"], st["parts"], st["frazil"]); d0 = full.day_of("2005-02-01") + st["day"]; carry = None
        for n in range(40):
            *x, p = roll(*x, loader.get(torch.tensor([d0 + n])), carry); carry = joint.carry; p = p[0].numpy(); uv = np.abs(p[4:]).max(0); k = int(uv.argmax())
            if n % 3 == 0: print(which, "day", st["day"] + n + 1, "SSS", " ".join(f"{q} {p[3, i]:.1f}" for q, i in cell.items()), f"max {p[3].max():.0f}; SST min {p[2].min():.1f} max {p[2].max():.1f}; fastest {uv[k]:.1f} m/s at {divmod(int(grid.ocean_cells[k]), 360)}", flush=True)
