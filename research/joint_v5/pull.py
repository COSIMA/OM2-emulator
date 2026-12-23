"""how hard CRPS and the spectral loss pull on each network, from epoch 26: the gradient of each on day 1, 10 and 30 of a rollout, and the angle between
them (the loss is CRPS + w x spectral: two backwards with the same noise, w = 0 and 2, give both), for the global and the regional spectral loss"""
import os, time, numpy as np, torch
torch.Tensor.pin_memory = lambda self, *a, **k: self
import full, fast; from full import T, nat, npl; from pathlib import Path
npl.WEATHER_PATH = Path("/scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt"); dev = torch.device("cpu"); torch.set_num_threads(64)
class Loader:
    def __init__(self, data, tables): self.data, self.tables, self.device = data, tables, dev
    def request(self, days): self.days = torch.as_tensor(days)
    def get(self): return T.JointLoader.finish(self, self.data.day_host(self.days))
grid, norm, step, ice, joint, losses, mask, area = full.build(dev); joint.core = joint._core
s = torch.load(T.ROOT / "native/joint_v5/snapshots/epoch_026.pt", map_location="cpu", weights_only=False); step.network.load_state_dict(s["network"]); ice.unet.load_state_dict(s["ice"])
nets = {"ocean": list(step.network.parameters()), "ice": list(ice.unet.parameters())}; data = full.Data(range(1979, 1981), grid, norm, dev); loader = Loader(data, npl.GridTables(grid, dev))
field, (w0, si, sj, _) = losses; tiles = fast.spectral_tiles(mask.cpu()); start = os.environ["START"]
def grads(w, tl, n, seed=5):
    torch.manual_seed(seed); [p.__setattr__("grad", None) for v in nets.values() for p in v]; seen = {}
    l, e = fast.window(joint, data, loader, torch.tensor([full.day_of(start)]).repeat_interleave(T.MEMBERS), n, {n - 1}, (field, (w, si, sj, tl)), mask, area, dev, T.MEMBERS, backward=lambda q: q.backward(), watch=seen)
    return {k: torch.cat([p.grad.flatten().double() for p in v]) for k, v in nets.items()}, e[-1], seen
for n in (1, 10, 30):
    t = time.time(); g0, e0, _ = grads(0.0, None, n); g2, e2, seen = grads(2.0, None, n); gt, et, _ = grads(2.0, tiles, n)
    for k, q in (("ocean", 0), ("ice", 1)):
        c = g0[k]; a = (g2[k] - c) / 2; b = (gt[k] - c) / 2; cos = lambda x, y: float(x @ y / (x.norm() * y.norm()))
        print(f"PULL start {start} day {n} {k} network: CRPS loss {float(e0[q]):.3f}, spectral (weight 1) global {float(e2[q] - e0[q]) / 2:.4f} half-regional {float(et[q] - e0[q]) / 2:.4f} | gradient size: CRPS {float(c.norm()):.3f}, spectral global {float(a.norm()):.3f}, half-regional {float(b.norm()):.3f} | weight for equal pull: global {float(c.norm() / a.norm()):.2f}, half-regional {float(c.norm() / b.norm()):.2f} | agreement with CRPS (cosine): global {cos(c, a):+.2f}, half-regional {cos(c, b):+.2f}; {time.time() - t:.0f} s", flush=True)
    if seen: full.watch_report([seen], 1, 0, dev, 26)
