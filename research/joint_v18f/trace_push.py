"""how hard the large-error loss pushes on the cells that run away, in the days before a pool run's blow-up: from a saved
pool state (POOL_STATE, its weights SNAP), day by day (no training): the day's large-error loss (x W_LARGE) and wavelet loss,
the cells furthest beyond their ACCESS-OM2 range, and the gradient of each loss with respect to the day's mean at those
cells (the push on that cell's value) against the median push over the cells it acts on"""
import os, sys, numpy as np, torch
torch.Tensor.pin_memory = lambda self, *a, **k: self
import full, fast; from full import T, nat, npl; from pathlib import Path
npl.WEATHER_PATH = Path("/scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt"); dev = torch.device("cpu"); torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
class Loader:
    def __init__(self, data, tables): self.data, self.tables, self.device = data, tables, dev
    def request(self, days): self.days = torch.as_tensor(days)
    def get(self): return T.JointLoader.finish(self, self.data.day_host(self.days))
grid, norm, step, ice, joint, losses, mask, area = full.build(dev); joint.core = joint._core; c = step.coupler
field, (w_ocean, wave_ocean, w_ice, wave_ice, spec_i, spec_j, w_large, large) = losses
s = torch.load(os.environ["SNAP"], map_location="cpu", weights_only=False); step.network.load_state_dict(s["network"]); ice.unet.load_state_dict(s["ice"])
q = torch.load(os.environ["POOL_STATE"], map_location="cpu", weights_only=False)
date = int(Path(os.environ["POOL_STATE"]).stem.split("_")[0][1:]); age = int(Path(os.environ["POOL_STATE"]).stem.split("_")[1][1:])
y = int(str(np.datetime64("1970-01-01") + np.timedelta64(date, "D"))[:4])
data = full.Data(range(y, min(y + 2, 2004)), grid, norm, dev); loader = Loader(data, npl.GridTables(grid, dev))
tm = np.flatnonzero(np.load("vbound/tmask.npy").ravel()); W = grid.mask.shape[1]
names = ("heat", "salt", "SST", "SSS", "u", "v", "eta"); WL = float(os.environ.get("W_LARGE", "25"))
last2, eta2, ip, ic, pa, fr = (q[k][:1].float() if k in ("last2", "eta2") else q[k][:1] for k in ("last2", "eta2", "ice_prev", "ice_cur", "parts", "frazil"))
lim = c.at_ocean(large.limit)[0]; carry = None; d = torch.tensor([date]); torch.manual_seed(5)
print(f"from {os.environ['POOL_STATE']} (day {age} of its run), weights {os.environ['SNAP']}; large-error weight {WL}", flush=True)
with torch.no_grad():
    for day in range(int(os.environ.get("DAYS", 16))):
        loader.request(d + day); D = loader.get(); zs = []
        for k in range(16):
            p, inew, pn, split, fr = joint(last2, eta2, ip, ic, pa, fr, T.npl.step_inputs(D, k), carry); carry = joint.carry
            last2 = torch.cat([last2[:, 6:], p[:, :6].float()], 1); eta2 = torch.cat([eta2[:, 1:], p[:, 6:7].float()], 1); ip, ic, pa = ic, inew, pn; zs.append(p[:, :7].float())
        zm = torch.stack(zs).mean(0)                                                    # (1, 7, H, W) the day's mean z (the loss's)
        truth = c.to_grid(torch.cat([data.day_z(d + day), data.eta_day_z(d + day)[:, None]], 1)).float()
        if not torch.isfinite(zm).all():
            print(f"day {age + day + 1}: non-finite", flush=True); break
        with torch.enable_grad():
            x = zm.clone().requires_grad_(); le = WL * large(x, truth); gl, = torch.autograd.grad(le, x)
            x = zm.clone().requires_grad_(); wv = w_ocean * wave_ocean(x, truth); gw, = torch.autograd.grad(wv, x)
        ex = c.at_ocean(large.excess(zm, truth))[0]; gl, gw = c.at_ocean(gl)[0].abs(), c.at_ocean(gw)[0].abs()
        r = ex / lim; top = r.flatten().topk(3).indices.tolist()
        on = gl > 0; share = float(ex.square().flatten().topk(10).values.sum() / ex.square().sum().clamp_min(1e-30))
        line = f"day {age + day + 1}: loss large-error {float(le):.4f} wavelet {float(wv):.4f}; cells beyond range {int((ex > 0).sum())}, top 10 hold {100 * share:.0f}% of the large-error sum; "
        for t in top:
            v, n = divmod(t, ex.shape[1]); cell = int(tm[n])
            line += (f"| {names[v]} ({cell // W},{cell % W}) {float(r[v, n]):.2f} ranges out (emulator z {float(c.at_ocean(zm)[0, v, n]):+.1f}, ACCESS {float(c.at_ocean(truth)[0, v, n]):+.1f}): "
                     f"push large-error {float(gl[v, n]):.2e} vs wavelet {float(gw[v, n]):.2e} ")
        line += f"| median push where large-error acts {float(gl[on].median()) if on.any() else 0:.2e}, wavelet median {float(gw.median()):.2e}"
        print(line, flush=True)
