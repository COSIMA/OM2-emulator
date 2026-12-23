"""free rollouts on CPU from a 2004 state with a checkpoint: each 8 steps the cells with the largest |z| of every ocean variable, and
what they look like. python where_grows.py CHECKPOINT DATE DAYS"""
import sys, os, numpy as np, torch
torch.Tensor.pin_memory = lambda self, *a, **k: self
import full, fast
from full import T, nat, npl, icep
from pathlib import Path
from scipy.ndimage import distance_transform_cdt
npl.WEATHER_PATH = Path("/scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt")
ckpt, date, n = sys.argv[1], sys.argv[2], int(sys.argv[3]); torch.manual_seed(0); dev = torch.device("cpu")
grid, norm, step, ice, joint, losses, mask, area = full.build(dev); joint.core = joint._core
s = torch.load(ckpt, map_location="cpu", weights_only=False); step.network.load_state_dict(s["network"]); ice.unet.load_state_dict(s["ice"]); print("epoch", s["epoch"])
y = int(date[:4]); data = full.Data(range(y - 1, y + 1), grid, norm, dev)
class L:
    device = dev; tables = npl.GridTables(grid, dev)
    def get(self, d): return T.JointLoader.finish(self, data.day_host(d))
c = joint.step.coupler; d0 = torch.tensor([full.day_of(date)]); loader = L()
tm = grid.mask.astype(bool); dist = distance_transform_cdt(np.concatenate([tm] * 3, 1), "chessboard")[:, 360:720]; h = joint.ht.numpy(); hm = step.surface_depth.numpy().mean(0)
last2 = data.true_start(d0, c.to_grid).last2; l2, fr, parts = data.ice_start(d0, dev); eta2 = data.eta_start(d0, c.to_grid); ip, ic = l2[:, :18], l2[:, 18:]; carry = None
names = ["heat", "salt", "SST", "SSS", "u", "v", "eta"]
peak = {}
def hook(name):
    def f(m, a, out):
        v = float(m.conv._raw.abs().max()) if hasattr(m.conv, "_raw") else 0.0
        peak[name] = max(peak.get(name, 0), float(out[0].abs().max()))
    return f
import unet as U
for nm, net in (("ocean", step.network), ("ice", ice.unet)):
    for k, m in net.named_modules():
        if isinstance(m, U.PartialConv): m.register_forward_hook(hook(nm + "." + k))
    def pre(nm):
        def f(m, a):
            x = a[0].abs(); b = x.amax((0, 2, 3)); k = int(b.argmax()); peak[nm + ".INPUT"] = max(peak.get(nm + ".INPUT", 0), float(b.max())); peak[nm + ".channel"] = k if float(b.max()) >= peak[nm + ".INPUT"] else peak.get(nm + ".channel", k)
        return f
    net.register_forward_pre_hook(pre(nm))
with torch.no_grad():
    for d in range(n):
        di = loader.get(d0 + d); tr = torch.cat([data.day_z(d0 + d)[0], data.eta_day_z(d0 + d)], 0).numpy()
        for k in range(16):
            inp = npl.step_inputs(di, k); pred, inew, parts, _, fr = joint(last2, eta2, ip, ic, parts, fr, inp, carry); carry = joint.carry
            last2 = torch.cat([last2[:, 6:], pred[:, :6].float()], 1); eta2 = torch.cat([eta2[:, 1:], pred[:, 6:7].float()], 1); ip, ic = ic, inew
            if k == 15:
                z = c.at_ocean(pred.float())[0].numpy(); phys = c.physical(c.at_ocean(pred[:, :6].float()).double(), inp["steps"])[0].numpy(); out = []
                for v in range(7):
                    e = np.abs(z[v] - tr[v]); i = int(np.nanargmax(e)); j, ii = np.unravel_index(grid.ocean_cells[i], tm.shape)
                    out.append(f"{names[v]} {z[v][i]:.1f} (true {tr[v][i]:.1f}{f', {phys[v][i]:.3g}' if v < 6 else ''}) @{j},{ii} lat {grid.latitude[j]:.0f} land {dist[j, ii]} depth {h[i]:.0f} h {hm[i]:.0f} ice {float(ic[0, icep.A, i].sum()):.2f}; rms {np.sqrt(np.nanmean(e**2)):.2f}")
                print(f"day {d + (k + 1) / 16:.1f}:\n   " + "\n   ".join(out), flush=True)
        print("   PEAK " + " ".join(f"{k}:{v:.3g}" for k, v in peak.items()), flush=True); peak.clear()
        if not torch.isfinite(pred).all(): break
