"""v11d pool runner's day-1 failure (SSS 1e17 ranges) on CPU, batch 1, eager: per step the SSS / salt extremes and the first non-finite"""
import os, torch
import full, fast; from full import T, nat, npl; from pathlib import Path
npl.WEATHER_PATH = Path("/scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt"); dev = torch.device("cuda")
class Loader:
    def __init__(self, data, tables): self.data, self.tables, self.device = data, tables, dev
    def request(self, days): self.days = torch.as_tensor(days)
    def get(self): return T.JointLoader.finish(self, {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in self.data.day_host(self.days).items()})
grid, norm, step, ice, joint, losses, mask, area = full.build(dev); c = step.coupler
if os.environ.get("EAGER") == "1": joint.core = joint._core
s = torch.load(os.environ["WEIGHTS"], map_location="cpu", weights_only=False); step.network.load_state_dict(s["network"]); ice.unet.load_state_dict(s["ice"])
start = os.environ.get("START", "1975-09-26"); y = int(start[:4]); day = full.day_of(start); data = full.Data(range(y, y + 1), grid, norm, dev); d = torch.tensor([day])
last2 = data.true_start(d, c.to_grid).last2; l2, fr, pa = data.ice_start(d, dev); eta2 = data.eta_start(d, c.to_grid); ip, ic = l2[:, :18], l2[:, 18:]
loader = Loader(data, npl.GridTables(grid, dev)); carry = None; ht = joint.ht
with torch.no_grad():
    for dd in range(1):
        loader.request(torch.tensor([day + dd])); D = loader.get()
        for k in range(4):
            with torch.autocast("cuda", dtype=torch.float16, enabled=os.environ.get("AMP", "1") == "1"):
                p, inew, pn, split, fr = joint(last2, eta2, ip, ic, pa, fr, T.npl.step_inputs(D, k), carry)
            carry = joint.carry
            sm, ss = norm.state(torch.tensor([(day + dd) * 16 + k], device=dev))
            e = c.at_ocean(p[:, :6].float()).double()[0] * ss[0] + sm[0]
            sc = e[1] / (nat.RHO0 * ht); sz = c.at_ocean(p[:, 3:4].float())[0, 0]
            n = int(sz.abs().argmax())
            print(f"DBG OFF={os.environ.get('OFF', '')} EAGER={os.environ.get('EAGER', '0')} AMP={os.environ.get('AMP', '1')} day {dd + 1} step {k}: finite {bool(torch.isfinite(p).all())}, frazil finite {bool(torch.isfinite(fr).all())}; SSS {float(e[3].min()):.3g}..{float(e[3].max()):.3g}, SSS z max |{float(sz.abs().max()):.3g}| at {n} (mean {float(sm[0, 3, n]):.3g} std {float(ss[0, 3, n]):.3g}); column S {float(sc.min()):.3g}..{float(sc.max()):.3g}; SST {float(e[2].min()):.3g}..{float(e[2].max()):.3g}", flush=True)
            last2 = torch.cat([last2[:, 6:], p[:, :6].float()], 1); eta2 = torch.cat([eta2[:, 1:], p[:, 6:7].float()], 1); ip, ic, pa = ic, inew, pn
