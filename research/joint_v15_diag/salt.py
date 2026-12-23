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
if case == "long":
    P = R + "native/joint_v14_long/pool/"; data = full.Data(range(1980, 1982), grid, norm, dev); fs = sorted((int(re.search(r"_a(\d+)_", f)[1]), int(f[1:].split("_")[0]), f) for f in os.listdir(P) if re.search(r"_a\d+_e14_1\.pt$", f))
    for nm, k in (("Arctic > 70N", la > 70), ("Antarctic < 62S", la < -62)):
        for a, d, f in [x for x in fs if x[0] % 30 == 0 and x[0] <= 360]:
            s = torch.load(P + f, map_location="cpu", weights_only=False); sm, ss = norm.state(torch.tensor([d * 16 - 1])); x = c.at_ocean(s["last2"][:, 6:].float())[0].double() * ss[0] + sm[0]; t, _ = true_day(data, d - 1); ti = data.day_host(torch.tensor([d - 1]))["ice_truth"][0].double(); I = s["ice_cur"][0].double(); p = s["parts"][0].double(); m = 86400 * 30 / 1000
            print(f"LONGSEASON {nm} {np.datetime64('1970-01-01') + np.timedelta64(d - 1, 'D')} day {a}: SSS model {aw(x[3], k):.2f} ACCESS {aw(t[3], k):.2f}; SST {aw(x[2], k):.2f} / {aw(t[2], k):.2f}; ice volume {aw(I[5:10].sum(0), k):.2f} / {aw(ti[5:10].sum(0), k):.2f} m; ice area {aw(I[:5].sum(0), k):.2f} / {aw(ti[:5].sum(0), k):.2f}; ice's water {aw(p[0], k) * m:+.2f} / {aw(ti[18], k) * m:+.2f} m a month; ice's salt {aw(p[1], k) * 1e6:+.2f} / {aw(ti[19], k) * 1e6:+.2f}", flush=True)
    sys.exit()
s = torch.load(R + "native/joint_v12_pool/snapshots/epoch_014.pt", map_location="cpu", weights_only=False); step.network.load_state_dict(s["network"]); ice.unet.load_state_dict(s["ice"])
y = int(date[:4]); d0 = full.day_of(date); data = full.Data(range(y, y + 1), grid, norm, dev); tables = npl.GridTables(grid, dev); d = torch.tensor([d0]); N = 8
class Loader:
    def __init__(self): self.data, self.tables, self.device = data, tables, dev
    def request(self, days): self.days = torch.as_tensor(days)
    def get(self): return T.JointLoader.finish(self, self.data.day_host(self.days))
joint.top = fast.surface.budget; f = sys.argv[3]; N = 2; ld = Loader()
if case == "drift":
    st = torch.load(R + "native/joint_v15f_long/pool/" + f, map_location="cpu", weights_only=False); last2, eta2, fr, ip, ic, pa = st["last2"], st["eta2"], st["frazil"], st["ice_prev"], st["ice_cur"], st["parts"]; joint.fast = tuple(x[None].double() for x in st["fast"])
else: joint.fast = data.fast_start(d, dev); last2 = data.true_start(d, c.to_grid).last2; l2, fr, pa = data.ice_start(d, dev); ip, ic = l2[:, :18], l2[:, 18:]; eta2 = data.eta_start(d, c.to_grid)
torch.manual_seed(0); joint.carry = carry = None; tot = 0; first = None
with torch.no_grad():
    for D in range(N):
        ld.request(d + D); di = ld.get()
        for q in range(16):
            p, inew, pa, _, fr = joint(last2, eta2, ip, ic, pa, fr, npl.step_inputs(di, q), carry); carry = joint.carry
            last2 = torch.cat([last2[:, 6:], p[:, :6].float()], 1); eta2 = torch.cat([eta2[:, 1:], p[:, 6:7].float()], 1); ip, ic = ic, inew
            first = joint.dbg[0] if first is None else first; tot = tot + joint.dbg[1:] / N
open_ = (ic[0, :5].sum(0) < .01) & (joint.ht > 500) & (la.abs() < 60)
for nm, k0 in (("tropics", open_ & (la.abs() < 25)), ("25-60", open_ & (la.abs() >= 25))):
    for lo, hi in ((-9, -1), (-1, -.5), (-.5, -.2), (-.2, .2), (.2, .5), (.5, 1), (1, 2), (2, 4), (4, 7), (7, 12)):
        k = k0 & (first > lo) & (first <= hi)
        if int(k.sum()) > 5: v = [aw(x, k) for x in tot]; print(f"SALT {date} {case} {nm} SSS departure {lo:+} to {hi:+}: {int(k.sum())} cells; psu a day: network {v[0]:+.4f}, rain-evaporation {v[1]:+.4f}, pull to normal {v[2]:+.4f}, limit {v[3]:+.4f}, total {sum(v):+.4f}", flush=True)
