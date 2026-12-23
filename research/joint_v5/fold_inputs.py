"""every channel the networks see, across the tripole fold, on ACCESS-OM2's states: jump from the top row to the first ghost row, over
the jump between the two rows below it, with the flags used, and with the other kind (centre/corner) and sign. Then one-day
and ten-day current errors by row from true starts (epoch 14), against persistence."""
import numpy as np, torch
torch.Tensor.pin_memory = lambda self, *a, **k: self
import full; from full import T, nat, npl, fast; from pathlib import Path
npl.WEATHER_PATH = Path("/scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt"); dev = torch.device("cpu"); torch.manual_seed(0)
grid, norm, step, ice, joint, losses, mask, area = full.build(dev); joint.core = joint._core; c = joint.step.coupler
class L:
    device = dev; tables = npl.GridTables(grid, dev)
    def __init__(self, d): self.data = d
    def get(self, d): return T.JointLoader.finish(self, self.data.day_host(d))
s = torch.load(T.ROOT / "native/joint_v5/snapshots/epoch_014.pt", map_location="cpu", weights_only=False); step.network.load_state_dict(s["network"]); ice.unet.load_state_dict(s["ice"])
data = full.Data(range(2004, 2005), grid, norm, dev); loader = L(data); seen = {}
def hook(nm):
    def f(m, a, k):
        x = a[0]
        if nm not in seen: seen[nm] = []
        if len(seen[nm]) < 8: seen[nm].append(x.detach().float()[0].numpy().copy())
    return f
for nm, net in (("ocean", step.network), ("ice", ice.unet)): net.register_forward_pre_hook(hook(nm), with_kwargs=True)
W = 360; i = np.arange(W); rows = {"299": [299], "298": [298], "296-297": [296, 297], "290-295": range(290, 296), "280-289": range(280, 290), "260-279": range(260, 280), "100-200": range(100, 201)}
J = grid.ocean_cells // 360; err = {}
with torch.no_grad():
    for t in ("2004-02-01", "2004-05-01", "2004-08-01", "2004-11-01"):
        d = torch.tensor([full.day_of(t)]); last2 = data.true_start(d, c.to_grid).last2; l2, fr, parts = data.ice_start(d, dev); eta2 = data.eta_start(d, c.to_grid); ip, ic = l2[:, :18], l2[:, 18:]; carry = None
        s0 = c.physical(c.at_ocean(last2[:, 6:]).double(), d * 16 - 1)[0].numpy()
        for n in range(10):
            di = loader.get(d + n)
            for k in range(16):
                inp = npl.step_inputs(di, k); pred, inew, parts, _, fr = joint(last2, eta2, ip, ic, parts, fr, inp, carry); carry = joint.carry
                last2 = torch.cat([last2[:, 6:], pred[:, :6].float()], 1); eta2 = torch.cat([eta2[:, 1:], pred[:, 6:7].float()], 1); ip, ic = ic, inew
            if n in (0, 9):
                p = c.physical(c.at_ocean(pred[:, :6].float()).double(), inp["steps"])[0].numpy(); e = c.physical(c.at_ocean(data.true_start(d + n + 1, c.to_grid).last2[:, 6:]).double(), inp["steps"])[0].numpy()
                for g, r in rows.items():
                    q = np.isin(J, list(r)); err.setdefault((n + 1, g), []).append([((p - e)[4:, q] ** 2).mean(), ((s0 - e)[4:, q] ** 2).mean()])
for (n, g), v in err.items(): v = np.sqrt(np.mean(v, 0)); print(f"day {n} row {g}: current error {v[0]:.4f}, persistence {v[1]:.4f}, ratio {v[0] / v[1]:.2f}")
for nm, net in (("ocean", step.network), ("ice", ice.unet)):
    x = np.stack(seen[nm][:8]); print(nm, "input", x.shape); pad = next((m for m in net.modules() if type(m).__name__ == "GridPad"), None)
    co = getattr(pad, "corner", getattr(pad, "in_corner", None)); ve = getattr(pad, "vector", getattr(pad, "in_vector", None)); print("flags found", co is not None, ve is not None, [a for a, _ in pad.named_buffers()] if pad is not None else None)
    for ch in range(x.shape[1]):
        a = x[:, ch]; top, below = a[:, 299], a[:, 298]; ok = (top != 0) & (below != 0)
        ref = np.sqrt(((top - below)[ok] ** 2).mean()) if ok.any() else np.nan; out = []
        for kind, g in (("centre", a[:, 299][:, (W - 1 - i) % W]), ("corner", a[:, 298][:, (W - 2 - i) % W])):
            for sg, q in (("+", 1), ("-", -1)):
                k2 = ok & (g != 0); out.append((np.sqrt(((q * g - top)[k2] ** 2).mean()) / ref if k2.any() else np.nan, kind + sg))
        used = "?" if co is None else ("corner" if bool(co.reshape(-1)[ch]) else "centre") + ("-" if bool((ve.reshape(-1)[ch] < 0) if ve.dtype.is_floating_point else ve.reshape(-1)[ch]) else "+")
        best = min(out)[1] if np.isfinite(ref) and ref > 0 else "-"; now = dict((b, a_) for a_, b in out).get(used, np.nan)
        print(f"  ch {ch}: used {used} jump {now:.2f}; best {best}; " + " ".join(f"{b} {a_:.2f}" for a_, b in out) + ("   <-- CHECK" if best != "-" and best != used and now > 1.5 * min(out)[0] else ""))
