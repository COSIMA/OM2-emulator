"""where does eta get below -ht/2 under the wild network? each step: eta in (from eta2) and out (from the step's output)"""
import os, numpy as np, torch
torch.Tensor.pin_memory = lambda self, *a, **k: self
import full, fast; from full import T, nat, npl; from pathlib import Path
npl.WEATHER_PATH = Path("/scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt"); dev = torch.device("cpu"); torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
class Loader:
    def __init__(self, data, tables): self.data, self.tables, self.device = data, tables, dev
    def request(self, days): self.days = torch.as_tensor(days)
    def get(self): return T.JointLoader.finish(self, self.data.day_host(self.days))
grid, norm, step, ice, joint, losses, mask, area = full.build(dev); joint.core = joint._core; c = step.coupler
g = torch.Generator().manual_seed(1)
with torch.no_grad():
    for p_ in step.network.parameters(): p_.add_(torch.randn(p_.shape, generator=g) * 0.05 * (p_.std() if p_.numel() > 1 and float(p_.std()) > 0 else 1.0))
step.network.register_forward_hook(lambda m, i, o: o * 25)
orig = joint._ocean; rec = {}
def wrapped(last2, eta2, *a, **k):
    out = orig(last2, eta2, *a, **k); rec["eta2"], rec["steps"], rec["out"] = eta2, a[1], out[0]; return out
joint._ocean = wrapped
day = full.day_of("1995-03-01"); data = full.Data(range(1995, 1996), grid, norm, dev); d = torch.tensor([day])
last2 = data.true_start(d, c.to_grid).last2; ip, fr, pa = data.ice_start(d, dev); eta2 = data.eta_start(d, c.to_grid); ic, ip = ip[:, 18:], ip[:, :18]
loader = Loader(data, npl.GridTables(grid, dev)); carry = None; ht = joint.ht.double()
with torch.no_grad():
    for dd in range(2):
        loader.request(torch.tensor([day + dd])); D = loader.get()
        for k in range(16):
            p, inew, pn, split, fr = joint(last2, eta2, ip, ic, pa, fr, T.npl.step_inputs(D, k), carry); carry = joint.carry
            st = rec["steps"]; emb, esb = joint.eta_norm.stats(st - 1); emn, esn = joint.eta_norm.stats(st)
            e_in = c.at_ocean(rec["eta2"][:, 1:2].float())[:, 0].double() * esb + emb
            e_out = c.at_ocean(rec["out"][:, 6:7].float())[:, 0].double() * esn + emn
            e_out_p = c.at_ocean(p[:, 6:7].float())[:, 0].double() * esn + emn
            bi, bo, bp = int((e_in < -0.5 * ht - 1e-6).sum()), int((e_out < -0.5 * ht - 1e-6).sum()), int((e_out_p < -0.5 * ht - 1e-6).sum())
            print(f"DBG day {dd + 1} step {k}: below -ht/2 in {bi}, out {bo}, pred {bp}; eta in {float(e_in.min()):.2f}..{float(e_in.max()):.2f}, out {float(e_out.min()):.2f}..{float(e_out.max()):.2f}", flush=True)
            if bo > bi:
                n = int(torch.nonzero(e_out[0] < -0.5 * ht - 1e-6)[0]); print(f"DBG  cell {n}: ht {float(ht[n]):.2f}, in {float(e_in[0, n]):.3f}, out {float(e_out[0, n]):.3f}, mean change {float(emn[0, n] - emb[0, n]):.3g}, std in {float(esb[0, n]):.3g} out {float(esn[0, n]):.3g}", flush=True)
            last2 = torch.cat([last2[:, 6:], p[:, :6].float()], 1); eta2 = torch.cat([eta2[:, 1:], p[:, 6:7].float()], 1); ip, ic, pa = ic, inew, pn
            if bo > bi: raise SystemExit
