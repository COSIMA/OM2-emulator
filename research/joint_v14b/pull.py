"""how hard CRPS and the spectral loss pull on each network, from epoch 26: the gradient of each on day 1, 10 and 30 of a rollout, and the angle between
them (the loss is CRPS + w x spectral: two backwards with the same noise, w = 0 and 2, give both), for the global and the regional spectral loss"""
import os, time, numpy as np, torch
torch.Tensor.pin_memory = lambda self, *a, **k: self
import full, fast; from full import T, nat, npl; from pathlib import Path
npl.WEATHER_PATH = Path("/scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt"); dev = torch.device("cpu"); torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "64")))
class Loader:
    def __init__(self, data, tables): self.data, self.tables, self.device = data, tables, dev
    def request(self, days): self.days = torch.as_tensor(days)
    def get(self): return T.JointLoader.finish(self, self.data.day_host(self.days))
grid, norm, step, ice, joint, losses, mask, area = full.build(dev); joint.core = joint._core
s = torch.load(T.ROOT / "native/joint_v5/snapshots/epoch_026.pt", map_location="cpu", weights_only=False); step.network.load_state_dict(s["network"]); ice.unet.load_state_dict(s["ice"])
nets = {"ocean": list(step.network.parameters()), "ice": list(ice.unet.parameters())}; data = full.Data(range(1979, 1981), grid, norm, dev); loader = Loader(data, npl.GridTables(grid, dev))
field, (_, wo, _, wi, si, sj, _) = losses; start = os.environ["START"]
def grads(w_o, w_i, n, seed=5):
    torch.manual_seed(seed); [p.__setattr__("grad", None) for v in nets.values() for p in v]; out = []
    fast.window(joint, data, loader, torch.tensor([full.day_of(start)]).repeat_interleave(T.MEMBERS), n, {n - 1}, (field, (w_o, wo, w_i, wi, si, sj, False)), mask, area, dev, T.MEMBERS, backward=lambda q: q.backward(), parts_out=out)
    return {k: torch.cat([p.grad.flatten().double() for p in v]) for k, v in nets.items()}, out[-1]
for n in (1, 10):
    t = time.time(); g0, _ = grads(0.0, 0.0, n); g1, e = grads(1.0, 1.0, n)
    for k, q in (("ocean", 0), ("ice", 3)):
        c = g0[k]; a = g1[k] - c
        print(f"PULL start {start} day {n} {k}: CRPS {float(e[q]):.3f}, wavelet (weight 1) {float(e[q + 1]):.3f}, old global (weight 1) {float(e[q + 2]):.4f} | gradient: CRPS {float(c.norm()):.3f}, wavelet {float(a.norm()):.3f} | weight for equal pull {float(c.norm() / a.norm()):.3f}; cosine {float(c @ a / (c.norm() * a.norm())):+.2f}; {time.time() - t:.0f} s", flush=True)
