"""the large-error loss's weight, as pull.py's for the wavelet loss: how hard CRPS and the large-error loss pull on each network, N days on from day 30 of the new loss's 40-day training windows (epoch 16's weights and states; only the last day has a gradient)"""
import os, time, types, torch
torch.Tensor.pin_memory = lambda self, *a, **k: self
import full, fast; from full import T, nat, npl; from pathlib import Path
npl.WEATHER_PATH = Path("/scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt"); dev = torch.device("cpu"); torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"])); V6 = T.ROOT / "native"
class Loader:
    def __init__(self, data, tables): self.data, self.tables, self.device = data, tables, dev
    def request(self, days): self.days = torch.as_tensor(days)
    def get(self): return T.JointLoader.finish(self, self.data.day_host(self.days))
grid, norm, step, ice, joint, losses, mask, area = full.build(dev); joint.core = joint._core
s = torch.load(V6 / "joint_v6_wavelet/snapshots/epoch_016.pt", map_location="cpu", weights_only=False); step.network.load_state_dict(s["network"]); ice.unet.load_state_dict(s["ice"])
w0 = int(os.environ["WIN"]); q = torch.load(V6 / f"joint_v6_wavelet_windows_016/state_win{w0}_30.pt", map_location="cpu", weights_only=False); day = w0 + 30; y = 1970 + int(day / 365.2425)
data = full.Data(range(y, y + 1), grid, norm, dev); loader = Loader(data, npl.GridTables(grid, dev)); two = lambda x: x.repeat_interleave(T.MEMBERS, 0)
data.true_start = lambda days, f: types.SimpleNamespace(last2=two(q["last2"])); data.eta_start = lambda days, f: two(q["eta2"])
data.ice_start = lambda days, device: (two(torch.cat([q["ice_prev"], q["ice_cur"]], 1)), two(q["frazil"]), two(q["parts"]))
nets = {"ocean": list(step.network.parameters()), "ice": list(ice.unet.parameters())}; field, (_, wo, _, wi, si, sj, _, large) = losses; names = ("heat", "salt", "SST", "SSS", "u", "v", "eta")
seen = []; inner = large.excess
def spy(p, t): x = inner(p, t); seen.append(x.detach()); return x
large.excess = spy
def grads(w, n):
    torch.manual_seed(5); [p.__setattr__("grad", None) for v in nets.values() for p in v]; out = []
    fast.window(joint, data, loader, torch.tensor([day]).repeat_interleave(T.MEMBERS), n, {n - 1}, (field, (0.0, wo, 0.0, wi, si, sj, w, large)), mask, area, dev, T.MEMBERS, backward=lambda l: l.backward(), parts_out=out)
    return {k: torch.cat([p.grad.flatten().double() for p in v]) for k, v in nets.items()}, out[-1]
for n in (1, 4):
    t = time.time(); g0, _ = grads(0.0, n); g1, e = grads(1.0, n); x = seen[-1]
    print(f"LARGE window {w0} day {30 + n}: loss {float(e[6]):.6f}, cells beyond {float(e[7]):.0f}:", {v: (int((x[:, i] > 0).sum()) // 2, round(float(x[:, i].max()), 1)) for i, v in enumerate(names)}, flush=True)
    for k in nets:
        c = g0[k]; a = g1[k] - c; print(f"   {k}: gradient CRPS {float(c.norm()):.3f}, large-error (weight 1) {float(a.norm()):.4f} | weight for equal pull {float(c.norm() / a.norm().clamp_min(1e-12)):.2f}; cosine {float(c @ a / (c.norm() * a.norm()).clamp_min(1e-12)):+.2f}; {time.time() - t:.0f} s", flush=True)
