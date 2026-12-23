"""the tests' judge: 60 days from ACCESS-OM2's state, 2 members, no gradients: python two_months.py CHECKPOINT START -> CRPS and the checks at days 1, 10, 40, 60"""
import sys, numpy as np, torch
torch.Tensor.pin_memory = lambda self, *a, **k: self
import full, fast; from full import T, nat, npl; from pathlib import Path
npl.WEATHER_PATH = Path("/scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt"); dev = torch.device("cpu"); torch.set_num_threads(64); torch.manual_seed(11)
ck, start = sys.argv[1:3]
class Loader:
    def __init__(self, data, tables): self.data, self.tables, self.device = data, tables, dev
    def request(self, days): self.days = torch.as_tensor(days)
    def get(self): return T.JointLoader.finish(self, self.data.day_host(self.days))
grid, norm, step, ice, joint, losses, mask, area = full.build(dev); joint.core = joint._core
s = torch.load(ck, map_location="cpu", weights_only=False); step.network.load_state_dict(s["network"]); ice.unet.load_state_dict(s["ice"])
y = int(start[:4]); data = full.Data(range(y, y + 1), grid, norm, dev); loader = Loader(data, npl.GridTables(grid, dev))
fast.WATCH_DAYS = (0, 9, 39, 59); seen = {}; field, (_, si, sj, *_) = losses
with torch.no_grad(): e = fast.window(joint, data, loader, torch.tensor([full.day_of(start)]).repeat_interleave(2), 60, set(), (field, (0.0, si, sj, None, 0.0)), mask, area, dev, 2, watch=seen)[1]
print(f"JUDGE {ck} {start}: CRPS only, ocean / ice: " + "; ".join(f"day {d}: {float(e[d - 1, 0]):.4f} / {float(e[d - 1, 1]):.4f}" for d in (1, 10, 40, 60)), flush=True); full.watch_report([seen], 1, 0, dev, s["epoch"])
