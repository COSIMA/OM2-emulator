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
    t = time.time(); trims.clear(); g = []; wd = []
    out = fast.window(joint, data, loader, torch.tensor([day]).repeat_interleave(T.MEMBERS), 1, {0}, losses, mask, area, dev, T.MEMBERS, backward=lambda l: l.backward(), start=st, pool=pool, parts_out=g, cells_out=wd)
    gn = sum(float(p.grad.norm() ** 2) for p in step.network.parameters() if p.grad is not None) ** .5; step.network.zero_grad(); ice.unet.zero_grad()
    print(f"SMOKE {name}: loss {float(out[0]):.4f}, terms {[round(float(x), 4) for x in g[-1]]}, ocean gradient {gn:.3g}, cells trimmed by the bound per step {trims[:16]}; {time.time() - t:.0f} s", flush=True)

# the training's per-cell report, on these days
W_LARGE, world, rank, epoch = 25.0, 1, 0, 0; cells = {}
for src in (0, 1):
    for vals, idx, ez in wd:
        for v_, i_, z_ in zip(vals.tolist(), idx.tolist(), ez.tolist()):
            if v_ > 0:
                k_ = (src, i_); d_ = cells.setdefault(k_, [0, 0.0, 0.0]); d_[0] += 1; d_[1] = max(d_[1], v_); d_[2] = max(d_[2], z_)
allc = [cells]
H_, W_ = grid.mask.shape; n_ = float(mask.sum()) * 7 * T.MEMBERS
for src, name in ((1, "pool"), (0, "ACCESS")):
    tot = {}
    for cc in allc:
        for (s_, i_), (nd, mx, mz) in cc.items():
            if s_ == src:
                t_ = tot.setdefault(i_, [0, 0.0, 0.0]); t_[0] += nd; t_[1] = max(t_[1], mx); t_[2] = max(t_[2], mz)
    top = sorted(tot.items(), key=lambda kv: -kv[1][0])[:8]
    vn = "heat salt SST SSS u v eta".split()
    print(f"CELLS epoch {epoch + 1} {name} windows: " + "; ".join(
        f"{vn[i_ // (H_ * W_)]} ({i_ % (H_ * W_) // W_},{i_ % W_}) {nd} days, up to {mx:.2g} ranges, push {W_LARGE * 2 * min(mz, fast.LargeErrorLoss.KNEE) / n_:.2e}"
        for i_, (nd, mx, mz) in top) if top else "none", flush=True)
t_ = torch.stack(g).double(); t_ = t_[torch.isfinite(t_).all(1)]; print("PUSH terms", t_[:, [1, 6, 7]].tolist())
