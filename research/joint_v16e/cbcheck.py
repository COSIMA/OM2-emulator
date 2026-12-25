"""does the ice's melt / freeze reach the surface and the currents? argv: start date, case (ctl, nowater: the ice's fresh water and salt off, double: twice, noheat: the ice's heat uptake off) or 'long' (the alarm-off run's season against ACCESS-OM2 / CICE)"""
import os, re, sys, numpy as np, torch, netCDF4
os.environ.setdefault("SHARP", "0.00390625 0.00390625"); 
import full, fast; from full import T, nat, npl; from pathlib import Path
npl.WEATHER_PATH = Path("/scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt"); dev = torch.device("cuda"); torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"])); R = "/scratch/pawsey0364/txs156/OM2-emulator/"
grid, norm, step, ice, joint, losses, mask, area = full.build(dev); c = step.coupler; A = c.cell_area.double().cpu(); g = netCDF4.Dataset(fast.baro.GRID); cells = torch.as_tensor(np.asarray(grid.ocean_cells))
F = lambda k: torch.from_numpy(np.ma.filled(g[k][:], 0).astype(np.float64)).squeeze(); lat, latc, dxu, dyu, hu = (F(k) for k in ("geolat_t", "geolat_c", "dxu", "dyu", "hu")); la = lat.view(-1)[cells]; date, case = "x", "x"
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
import surface
import surface
W = os.environ["WEIGHTS"]; s = torch.load(W, map_location="cpu", weights_only=False); step.network.load_state_dict(s["network"]); ice.unet.load_state_dict(s["ice"]); print("weights", W, flush=True)
data = full.Data(range(1985, 1987), grid, norm, dev); tables = npl.GridTables(grid, dev)
class Loader:
    def __init__(self): self.data, self.tables, self.device = data, tables, dev
    def request(self, days): self.days = torch.as_tensor(days)
    def get(self): return T.JointLoader.finish(self, {k: v.to(dev) for k, v in self.data.day_host(self.days).items()})
ld = Loader(); joint.core = joint._core; joint.top = surface.budget
H, Wd = grid.mask.shape; wet = torch.as_tensor(np.asarray(grid.mask), device=dev).double()
ht = F("ht").to(dev); shelf = (ht > 0) & (ht < 200); deep = ht >= 1000
def hp(x):      # the 2-cell part: x minus its 1-2-1 (x then y) filtered self, over wet cells
    E = lambda a: torch.roll(a, -1, -1); Wr = lambda a: torch.roll(a, 1, -1); N = lambda a: torch.cat([a[1:], a[-1:]], 0); S = lambda a: torch.cat([a[:1], a[:-1]], 0)
    m = wet; e = x * m; d = Wr(m) + 2 * m + E(m); e1 = torch.where(d > 0, (Wr(e) + 2 * e + E(e)) / d.clamp_min(1e-12), x) * m
    d = S(m) + 2 * m + N(m); e2 = torch.where(d > 0, (S(e1) + 2 * e1 + N(e1)) / d.clamp_min(1e-12), x) * m
    return (x - e2) * m
def cb(x):      # strict checkerboard amplitude: |mean of x (-1)^(i+j) over 3x3 blocks| ~ local alternation
    j, i = torch.meshgrid(torch.arange(H, device=dev), torch.arange(Wd, device=dev), indexing="ij"); return x * ((-1.0) ** (i + j)) * wet
rms = lambda x, k: float(x[k].pow(2).mean().sqrt())
for date in ("1985-03-01", "1985-09-01", "1986-01-15"):
    d0 = full.day_of(date); d2 = torch.tensor([d0]); joint.carry = None; joint.bal_tau = None; joint.fast = data.fast_start(d2, dev)
    last2 = data.true_start(d2, c.to_grid).last2; l2, fr, pa = data.ice_start(d2, dev); eta2 = data.eta_start(d2, c.to_grid); ip, ic, carry = l2[:, :18], l2[:, 18:], None
    with torch.no_grad():
        for day in range(int(os.environ.get("DAYS", "5"))):
            ld.request(torch.tensor([d0 + day])); di = ld.get()
            for q in range(16):
                with torch.autocast("cuda", dtype=torch.float16): p, inew, pa, _, fr = joint(last2, eta2, ip, ic, pa, fr, npl.step_inputs(di, q), carry)
                carry = joint.carry; last2 = torch.cat([last2[:, 6:], p[:, :6].float()], 1); eta2 = torch.cat([eta2[:, 1:], p[:, 6:7].float()], 1); ip, ic = ic, inew
            em, es = joint.eta_norm.stats(torch.tensor([(d0 + day + 1) * 16])); eta_m = c.to_grid((c.at_ocean(eta2[:, -1:]).double()[:, 0] * es[0] + em[0])[:, None])[0, 0].double()
            tv = data.eta_day_z(torch.tensor([d0 + day]))[0].double(); tm, ts = joint.eta_norm.stats(torch.tensor([(d0 + day) * 16 + 8])); eta_t = c.to_grid((tv * ts[0] + tm[0])[None, None].float())[0, 0].double()
            hm, htr = hp(eta_m), hp(eta_t); fin = bool(torch.isfinite(eta_m).all())
            print(f"CB {date} day {day + 1}: finite {fin}; 2-cell sea level rms (m) model shelf {rms(hm, shelf):.4f} deep {rms(hm, deep):.4f} | ACCESS shelf {rms(htr, shelf):.4f} deep {rms(htr, deep):.4f}; max |model 2-cell| {float(hm.abs().max()):.3f} m", flush=True)
