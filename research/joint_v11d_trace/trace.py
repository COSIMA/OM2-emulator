"""v11d under a wild network (x25): which term heats / freshens the runaway column? the hottest and the freshest cell each step"""
import os, torch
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
day = full.day_of("1995-03-01"); data = full.Data(range(1995, 1996), grid, norm, dev); d = torch.tensor([day])
last2 = data.true_start(d, c.to_grid).last2; ip, fr, pa = data.ice_start(d, dev); eta2 = data.eta_start(d, c.to_grid); ic, ip = ip[:, 18:], ip[:, :18]
loader = Loader(data, npl.GridTables(grid, dev)); carry = None; mass = None
with torch.no_grad():
    for dd in range(int(os.environ.get('NDAYS', '6'))):
        loader.request(torch.tensor([day + dd])); D = loader.get()
        for k in range(16):
            p, inew, pn, split, fr = joint(last2, eta2, ip, ic, pa, fr, T.npl.step_inputs(D, k), carry); carry = joint.carry
            t = fast.TRACE; mass = t["col: mass"]
            new = t["col: before"] + t["col: fluxes x dt"] + t["col: prescribed"] + t["col: transported"]
            Tc = new[0, 0] / (nat.CP0 * mass); Sc = new[0, 1] / mass
            if k % 4: continue
            for what, n in (("hottest", int(Tc.argmax())), ("freshest", int(Sc.argmin()))):
                ch = 0 if what == "hottest" else 1; sc = nat.CP0 * mass[n] if ch == 0 else mass[n]
                parts = {k_: float(t[k_][0, ch, n] / sc) for k_ in ("col: before", "col: fluxes x dt", "col: prescribed", "col: transported")}
                fl = {k_: float(v[0, n]) for k_, v in t.items() if k_.startswith("heat" if ch == 0 else "salt")}
                print(f"TRACE day {dd + 1} step {k} {what} cell {n} (ht {float(joint.ht[n]):.0f} m): column {'T' if ch == 0 else 'S'} " + ", ".join(f"{k_[5:]} {v:.3g}" for k_, v in parts.items())
                      + " | fluxes (W/m2 or kg/m2/s): " + ", ".join(f"{k_.split(': ')[1]} {v:.3g}" for k_, v in fl.items()), flush=True)
            last2 = torch.cat([last2[:, 6:], p[:, :6].float()], 1); eta2 = torch.cat([eta2[:, 1:], p[:, 6:7].float()], 1); ip, ic, pa = ic, inew, pn
