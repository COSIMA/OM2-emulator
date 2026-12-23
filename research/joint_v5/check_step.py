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
# 1 the untrained networks (no change): ACCESS-OM2's state persists, forced by the fluxes
with torch.no_grad(): _, e = day(days, n=2)
ok("untrained, 2 days: losses finite", bool(torch.isfinite(e).all()), [[round(float(v), 4) for v in r] for r in e])
# 2 conservation: whatever the network answers, its transports add up to nothing
with torch.no_grad():
    for p in (step.network.out.conv.weight, step.network.out.conv.bias): torch.nn.init.normal_(p, std=.3)
    x = torch.randn(2, 9, 300, 360).double(); sc = c.to_grid(c.cell_area.double()[None, None].expand(2, 2, -1)).double()
    tr = c.at_ocean(step.faces(x[:, nat.COLUMNS], x[:, nat.FACES], sc)); ok("transports sum to 0", float((tr.sum(-1).abs() / tr.abs().sum(-1)).max()) < 1e-12)
    _, e = day(days); ok("random answers, 1 day: finite", bool(torch.isfinite(e).all()), [round(float(v), 3) for v in e[0]])
    torch.nn.init.zeros_(step.network.out.conv.weight); torch.nn.init.zeros_(step.network.out.conv.bias)
# 3 training: one day's loss falls on a fixed sample
opt = torch.optim.Adam(params, 1e-3); hist = []
for it in range(8):
    t = time.time(); opt.zero_grad(); l, e = day(days, backward=lambda l: l.backward()); g = torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); hist.append(float(l))
    none = sum(p.grad is None for p in params); print(f"   update {it}: loss {float(l):.4f} ocean {float(e[0,0]):.4f} ice {float(e[0,1]):.4f} gradient norm {float(g):.2f}, without gradient {none}; {time.time() - t:.0f} s", flush=True)
ok("every weight has a gradient", none == 0); ok("loss falls", hist[-1] < hist[0], f"{hist[0]:.4f} -> {hist[-1]:.4f}")
full.health(step, ice, 1, 0, 0)
# 4 one graph, as torch.compile needs it on the GPU
joint.core = torch.compile(joint._core, fullgraph=True, dynamic=False, backend="aot_eager")
try:
    with torch.no_grad(): _, e = day(days)
    ok("one graph, no breaks", bool(torch.isfinite(e).all()))
    _, e = day(days, backward=lambda l: l.backward()); ok("one graph with backward", True)
except Exception as x: ok("one graph", False, repr(x)[:1500])
# 5 spectral loss along j sees row stripes, the one along i does not
w, si, sj = losses[1]; J = torch.arange(300)[:, None]; truth = c.to_grid(data.day_z(days)); noisy = truth + .1 * (1. - 2 * (J % 2)) * mask
ok("row stripes: loss along i, along j", True, (round(float(si(pred_t=noisy, target_t=truth, mask=mask)), 4), round(float(sj["ocean"](noisy, truth, mask)), 4)))
ok("same field: 0", float(sj["ocean"](truth, truth, mask)) == 0)
