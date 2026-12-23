"""v9 on CPU: one day from a saved free-run state through fast.window as a pool window (large-error + wavelet, with a backward), and one from ACCESS-OM2; the bound's trims counted"""
import os, time, torch
torch.Tensor.pin_memory = lambda self, *a, **k: self
import full, fast; from full import T, nat, npl; from pathlib import Path
npl.WEATHER_PATH = Path("/scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt"); dev = torch.device("cpu"); torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
class Loader:
    def __init__(self, data, tables): self.data, self.tables, self.device = data, tables, dev
    def request(self, days): self.days = torch.as_tensor(days)
    def get(self): return T.JointLoader.finish(self, self.data.day_host(self.days))
grid, norm, step, ice, joint, losses, mask, area = full.build(dev); joint.core = joint._core
s = torch.load(T.ROOT / "native/joint_v8_large/snapshots/epoch_015.pt", map_location="cpu", weights_only=False); step.network.load_state_dict(s["network"]); ice.unet.load_state_dict(s["ice"])
trims = []; lim = step.faces.limit
def spy(*a):
    out = lim(*a); trims.append(int(out[3].sum())); return out
step.faces.limit = spy
q = torch.load(T.ROOT / "native/joint_v8_large_free_015/state_test_180.pt", map_location="cpu", weights_only=False)
day = full.day_of("1995-03-01"); data = full.Data(range(1995, 1996), grid, norm, dev); loader = Loader(data, npl.GridTables(grid, dev))
start = {k: q[k].repeat_interleave(T.MEMBERS, 0) for k in ("last2", "eta2", "ice_prev", "ice_cur", "parts", "frazil")}
for name, st, pool in (("pool", start, True), ("ACCESS", None, False)):
    t = time.time(); trims.clear(); g = []
    out = fast.window(joint, data, loader, torch.tensor([day]).repeat_interleave(T.MEMBERS), 1, {0}, losses, mask, area, dev, T.MEMBERS, backward=lambda l: l.backward(), start=st, pool=pool, parts_out=g)
    gn = sum(float(p.grad.norm() ** 2) for p in step.network.parameters() if p.grad is not None) ** .5; step.network.zero_grad(); ice.unet.zero_grad()
    print(f"SMOKE {name}: loss {float(out[0]):.4f}, terms {[round(float(x), 4) for x in g[-1]]}, ocean gradient {gn:.3g}, cells trimmed by the bound per step {trims[:16]}; {time.time() - t:.0f} s", flush=True)
