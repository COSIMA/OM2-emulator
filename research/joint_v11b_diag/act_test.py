"""how often each v11b bound acts in 10-day rollouts from ACCESS-OM2, per epoch of bare's weights (forward only)"""
import os, torch
import full, fast; from full import T, npl; from pathlib import Path
npl.WEATHER_PATH = Path("/scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt"); dev = torch.device("cuda")
class Loader:
    def __init__(self, data, tables): self.data, self.tables, self.device = data, tables, dev
    def request(self, days): self.days = torch.as_tensor(days)
    def get(self): return T.JointLoader.finish(self, {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in self.data.day_host(self.days).items()})
grid, norm, step, ice, joint, losses, mask, area = full.build(dev); joint.core = joint._core
W = os.environ["WEIGHTS"]; s = torch.load(W, map_location="cpu", weights_only=False)
step.network.load_state_dict(s["network"]); ice.unet.load_state_dict(s["ice"])
for start in ("1985-03-10", "1999-09-20", "1992-12-01"):
    torch.manual_seed(0); y = int(start[:4]); day = full.day_of(start); data = full.Data(range(y, y + 1), grid, norm, dev); d = torch.tensor([day])
    with torch.no_grad():
        out = fast.window(joint, data, Loader(data, npl.GridTables(grid, dev)), d.repeat_interleave(T.MEMBERS), 10, set(), losses, mask, area, dev, T.MEMBERS, parts_out=[])
print(f"ACT {os.path.basename(os.path.dirname(os.path.dirname(W)))} {os.path.basename(W)}: " + "; ".join(f"{k} {100 * a / n:.3f}%" for k, (a, n) in fast.ACT.items()), flush=True)
