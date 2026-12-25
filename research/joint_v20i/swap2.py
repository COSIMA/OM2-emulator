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
torch.manual_seed(0); joint.carry = carry = None; joint.fast = data.fast_start(d, dev); last2 = data.true_start(d, c.to_grid).last2; l2, fr, pa = data.ice_start(d, dev); ip, ic = l2[:, :18], l2[:, 18:]; eta2 = data.eta_start(d, c.to_grid); ld = Loader()
st = torch.load(R + "native/joint_v14_long/pool/" + sys.argv[3], map_location="cpu", weights_only=False)      # the alarm-off run's state: which half is put in place of ACCESS-OM2's / CICE's
if case in ("driftocean", "both"): last2, eta2, fr, joint.fast = st["last2"], st["eta2"], st["frazil"], tuple(x[None].double() for x in st["fast"]); carry = joint.carry = st.get("carry")
if case in ("driftice", "both"): ip, ic, pa = st["ice_prev"], st["ice_cur"], st["parts"]
GR = {"onlyareavol": slice(0, 10), "onlysnow": slice(10, 15), "onlyrest": slice(15, 18)}
if case in GR:
    ip, ic = ip.clone(), ic.clone(); ip[:, GR[case]] = st["ice_prev"][:, GR[case]].to(ip); ic[:, GR[case]] = st["ice_cur"][:, GR[case]].to(ic)
if case == "onlyfluxes": pa = st["parts"]
kk = la > 70
for nm, X in (("drifted", st["ice_cur"][0].double()), ("CICE", l2[0, 18:].double())): print(f"SWAPSTATE {date} {nm}: " + " ".join(f"{aw(X[j], kk):.3f}" for j in range(18)), flush=True) if case == "onlysnow" else None
print("SWAP start", date, case, "carry", None if carry is None else type(carry).__name__, "keys", sorted(st), flush=True)
core0 = joint.core; seen = {}
def core(*a): o = core0(*a); seen["tau"] = o[8] + norm._flux(a[14])[:, 2:4].double(); return o
joint.core = core; rec = {"x": [], "eta": [], "tau": [], "flux": [], "a": []}
with torch.no_grad():
    for D in range(N):
        ld.request(d + D); di = ld.get(); X = E = Q = W = 0
        for q in range(16):
            pin = pa.clone()
            if case == "nowater": pin[:, :2] = 0
            if case == "double": pin[:, :2] *= 2
            if case == "noheat": pin[:, 2] = 0
            p, inew, pa, _, fr = joint(last2, eta2, ip, ic, pin, fr, npl.step_inputs(di, q), carry); carry = joint.carry
            last2 = torch.cat([last2[:, 6:], p[:, :6].float()], 1); eta2 = torch.cat([eta2[:, 1:], p[:, 6:7].float()], 1); ip, ic = ic, inew
            sm, ss = norm.state(torch.tensor([(d0 + D) * 16 + q])); em, es = joint.eta_norm.stats(torch.tensor([(d0 + D) * 16 + q])); X = X + (c.at_ocean(p[:, :6].float())[0].double() * ss[0] + sm[0]) / 16; E = E + (c.at_ocean(p[:, 6:7].float())[0, 0].double() * es[0] + em[0]) / 16; Q = Q + seen["tau"][0] / 16; W = W + pa[0].double() / 16
        for k_, v in zip(("x", "eta", "tau", "flux", "a"), (X, E, Q, W, ic[0, :5].sum(0).double())): rec[k_].append(v)
out = {k_: torch.stack(v) for k_, v in rec.items()}; tr = [true_day(data, d0 + D) for D in (-1, *range(N))]; out["tx"], out["te"] = torch.stack([t[0] for t in tr]), torch.stack([t[1] for t in tr]); out["tflux"] = torch.stack([data.day_host(d + D)["ice_truth"][0, 18:24].double() for D in range(N)])

k = (la > 70); m = 86400 * 30 / 1000; tf = out["tflux"]; ti = torch.stack([data.day_host(d + D)["ice_truth"][0, :5].sum(0).double() for D in range(N)])
f = lambda v: " ".join(f"{x:+.2f}" for x in v)
print(f"SWAP {date} {case}: ice's water by day {f([aw(out['flux'][D, 0], k) * m for D in range(N)])} | CICE {f([aw(tf[D, 0], k) * m for D in range(N)])}; mean {sum(aw(out['flux'][D, 0], k) for D in range(N)) * m / N:+.3f} / {sum(aw(tf[D, 0], k) for D in range(N)) * m / N:+.3f}; ice area first, last {aw(out['a'][0], k):.3f} {aw(out['a'][-1], k):.3f} / {aw(ti[0], k):.3f} {aw(ti[-1], k):.3f}; SST {aw(out['x'][0, 2], k):.2f} {aw(out['x'][-1, 2], k):.2f} / {aw(out['tx'][1, 2], k):.2f} {aw(out['tx'][-1, 2], k):.2f}; SSS {aw(out['x'][0, 3], k):.2f} {aw(out['x'][-1, 3], k):.2f} / {aw(out['tx'][1, 3], k):.2f} {aw(out['tx'][-1, 3], k):.2f}", flush=True)
