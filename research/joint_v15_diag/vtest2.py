"""does the ice's melt / freeze reach the surface and the currents? argv: start date, case (ctl, nowater: the ice's fresh water and salt off, double: twice, noheat: the ice's heat uptake off) or 'long' (the alarm-off run's season against ACCESS-OM2 / CICE)"""
import os, re, sys, numpy as np, torch, netCDF4
os.environ["SHARP"] = "0 0"; torch.Tensor.pin_memory = lambda self, *a, **k: self
import full, fast; from full import T, nat, npl; from pathlib import Path
npl.WEATHER_PATH = Path("/scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt"); dev = torch.device("cpu"); torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"])); R = "/scratch/pawsey0364/txs156/OM2-emulator/"
grid, norm, step, ice, joint, losses, mask, area = full.build(dev); joint.core = joint._core; c = step.coupler; A = c.cell_area.double(); g = netCDF4.Dataset(fast.baro.GRID); cells = torch.as_tensor(np.asarray(grid.ocean_cells))
F = lambda k: torch.from_numpy(np.ma.filled(g[k][:], 0).astype(np.float64)).squeeze(); lat, latc, dxu, dyu, hu = (F(k) for k in ("geolat_t", "geolat_c", "dxu", "dyu", "hu")); la = lat.view(-1)[cells]; date, case = sys.argv[1], sys.argv[2]
aw = lambda x, k: float((x[k] * A[k]).sum() / A[k].sum())
def true_day(data, d):
    sm, ss = norm.state(torch.tensor([d * 16 + 8])); x = data.day_z(torch.tensor([d]))[0].double() * ss[0] + sm[0]; em, es = joint.eta_norm.stats(torch.tensor([d * 16 + 8])); return x, data.eta_day_z(torch.tensor([d]))[0].double() * es[0] + em[0]
# vtest (2026-12-22): does the network shrink a departure far outside ACCESS's range? argv: date, case (ctl sss sst both), run, epoch
run, ep = sys.argv[3], sys.argv[4]; ND = 5
s = torch.load(R + f"native/{run}/snapshots/epoch_{ep}.pt", map_location="cpu", weights_only=False); step.network.load_state_dict(s["network"]); ice.unet.load_state_dict(s["ice"])
y = int(date[:4]); d0 = full.day_of(date); data = full.Data(range(y, y + 1), grid, norm, dev); tables = npl.GridTables(grid, dev); d = torch.tensor([d0])
class Loader:
    def __init__(self): self.data, self.tables, self.device = data, tables, dev
    def request(self, days): self.days = torch.as_tensor(days)
    def get(self): return T.JointLoader.finish(self, self.data.day_host(self.days))
joint.top = fast.surface.budget; ld = Loader()
joint.fast = data.fast_start(d, dev); last2 = data.true_start(d, c.to_grid).last2; l2, fr, pa = data.ice_start(d, dev); ip, ic = l2[:, :18], l2[:, 18:]; eta2 = data.eta_start(d, c.to_grid)
lon = F("geolon_t").view(-1)[cells]
def patch(la0, lo0, r=800e3):   # Gaussian in great-circle distance
    p1, p2, dl = torch.deg2rad(la), torch.deg2rad(torch.tensor(la0, dtype=torch.float64)), torch.deg2rad(lon - lo0)
    dist = 6.371e6 * torch.arccos((torch.sin(p1) * torch.sin(p2) + torch.cos(p1) * torch.cos(p2) * torch.cos(dl)).clamp(-1, 1)); return torch.exp(-0.5 * (dist / r) ** 2)
P = {"E Pacific 8S 245E": patch(-8, 245), "N Atlantic 55N 330E": patch(55, 330), "S Ocean 50S 100E": patch(-50, 100), "N Pacific 30N 180E": patch(30, 180)}
w = sum(P.values()); sm, ss = norm.state(torch.tensor([d0 * 16 - 1]))
amp = {"ctl": (0, 0), "sss": (0, 3), "sst": (3, 0), "both": (3, 3)}[case]
for v, a in zip((2, 3), amp):
    if a:
        dz = c.to_grid((a * w / ss[0][v].double())[None, None].float())[:, 0]
        last2[:, v] += dz; last2[:, 6 + v] += dz
out = []
def record(k):
    sm_, ss_ = norm.state(torch.tensor([d0 * 16 + k * 16 - 1])); x = c.at_ocean(last2[:, 6:].float())[0].double() * ss_[0] + sm_[0]
    out.append(torch.stack([x[2], x[3], x[0] / (nat.CP0 * nat.RHO0 * joint.ht), x[1] / (nat.RHO0 * joint.ht)]))
torch.manual_seed(0); joint.carry = carry = None; record(0)
with torch.no_grad():
    for D in range(ND):
        ld.request(d + D); di = ld.get()
        for q in range(16):
            p, inew, pa, _, fr = joint(last2, eta2, ip, ic, pa, fr, npl.step_inputs(di, q), carry); carry = joint.carry
            last2 = torch.cat([last2[:, 6:], p[:, :6].float()], 1); eta2 = torch.cat([eta2[:, 1:], p[:, 6:7].float()], 1); ip, ic = ic, inew
        record(D + 1); print(f"VT {run} {case} day {D + 1} done", flush=True); torch.save({"x": torch.stack(out), "P": P, "A": A}, f"/scratch/pawsey0364/txs156/OM2-emulator/native/vt/vt_{run}_{case}.pt")
torch.save({"x": torch.stack(out), "P": P, "A": A}, f"/tmp/vt_{run}_{case}.pt")
