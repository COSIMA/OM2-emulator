"""v5's coupled step, losses and backward on a CPU, from ACCESS-OM2's states (no GPU): python check_step.py"""
import os, time
import numpy as np, torch
torch.Tensor.pin_memory = lambda self, *a, **k: self
import full, fast
from full import T, nat, npl, icep
from pathlib import Path
npl.WEATHER_PATH = Path("/scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt")
torch.manual_seed(1); dev = torch.device("cpu"); torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 32)))
class CpuLoader:
    def __init__(self, data, tables): self.data, self.tables, self.device = data, tables, dev
    def request(self, days): self.days = torch.as_tensor(days)
    def get(self): return T.JointLoader.finish(self, self.data.day_host(self.days))
ok = lambda name, good, v="": print(("PASS " if good else "FAIL ") + name, v, flush=True)
t = time.time(); grid, norm, step, ice, joint, losses, mask, area = full.build(dev); print(f"built in {time.time() - t:.0f} s")
params = list(step.network.parameters()) + list(ice.unet.parameters()); print("weights", sum(p.numel() for p in params))
data = full.Data(range(1979, 1981), grid, norm, dev); loader = CpuLoader(data, npl.GridTables(grid, dev))
c = joint.step.coupler; compiled = joint.core; joint.core = joint._core
days = torch.tensor([full.day_of("1980-01-20")]).repeat_interleave(T.MEMBERS)
def day(loader_days, backward=None, n=1):
    return fast.window(joint, data, loader, loader_days, n, set(range(n)) if backward else set(), losses, mask, area, dev, T.MEMBERS, backward=backward)
# 3 training: one day's loss falls on a fixed sample
opt = torch.optim.Adam(params, full.LR_OCEAN); hist = []
for it in range(40):
    t = time.time(); opt.param_groups[0]["lr"] = full.LR_OCEAN * min(1.0, (it + 1) / full.WARMUP_UPDATES); opt.zero_grad(); l, e = day(days, backward=lambda l: l.backward()); g = torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); hist.append(float(l))
    none = sum(p.grad is None for p in params); print(f"   update {it}: loss {float(l):.4f} ocean {float(e[0,0]):.4f} ice {float(e[0,1]):.4f} gradient norm {float(g):.2f}, without gradient {none}; {time.time() - t:.0f} s", flush=True)
ok("every weight has a gradient", none == 0); ok("loss falls", hist[-1] < hist[0], f"{hist[0]:.4f} -> {hist[-1]:.4f}")
full.health(step, ice, 1, 0, 0)
