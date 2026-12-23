"""which v11b bound makes the training gradient grow? bare epoch 17's weights (gradient ~19 against ~1 up to epoch 13);
training windows from ACCESS-OM2 starts, the gradient (before clipping) with all bounds on, and with each one off (OFF)"""
import os, time, torch
import sys
if os.environ.get("DEV", "cpu") == "cpu": torch.Tensor.pin_memory = lambda self, *a, **k: self
import full, fast; from full import T, npl; from pathlib import Path
npl.WEATHER_PATH = Path("/scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt"); dev = torch.device(os.environ.get("DEV", "cpu")); torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
class Loader:
    def __init__(self, data, tables): self.data, self.tables, self.device = data, tables, dev
    def request(self, days): self.days = torch.as_tensor(days)
    def get(self): return T.JointLoader.finish(self, {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in self.data.day_host(self.days).items()})
grid, norm, step, ice, joint, losses, mask, area = full.build(dev); joint.core = joint._core
s = torch.load(os.environ["WEIGHTS"], map_location="cpu", weights_only=False)
step.network.load_state_dict(s["network"]); ice.unet.load_state_dict(s["ice"])
n_days, grads = int(os.environ.get("NDAYS", "8")), None
for start in os.environ.get("STARTS", "1985-03-10,1999-09-20").split(","):
    torch.manual_seed(0); t = time.time()
    y = int(start[:4]); day = full.day_of(start); data = full.Data(range(y, y + 1), grid, norm, dev); d = torch.tensor([day])
    for p in list(step.network.parameters()) + list(ice.unet.parameters()): p.grad = None
    per_day = []
    def bw(l):
        l.backward()
        per_day.append(sum(float(p.grad.norm() ** 2) for p in step.network.parameters() if p.grad is not None) ** .5)
    g_days = set(range(n_days - 3, n_days))
    out = fast.window(joint, data, Loader(data, npl.GridTables(grid, dev)), d.repeat_interleave(T.MEMBERS), n_days, g_days, losses, mask, area, dev, T.MEMBERS, backward=bw, parts_out=[])
    go = sum(float(p.grad.norm() ** 2) for p in step.network.parameters() if p.grad is not None) ** .5
    gi = sum(float(p.grad.norm() ** 2) for p in ice.unet.parameters() if p.grad is not None) ** .5
    print(f"GRAD OFF={os.environ.get('OFF', '') or 'none'} start {start}: loss {float(out[0]):.4f}; gradient ocean {go:.3g} ice {gi:.3g}; ocean cumulative by day {[round(x, 2) for x in per_day]}; {time.time() - t:.0f} s", flush=True)
