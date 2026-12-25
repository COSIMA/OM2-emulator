"""does the ice's melt / freeze reach the surface and the currents? argv: start date, case (ctl, nowater: the ice's fresh water and salt off, double: twice, noheat: the ice's heat uptake off) or 'long' (the alarm-off run's season against ACCESS-OM2 / CICE)"""
import os, re, sys, numpy as np, torch, netCDF4
os.environ.setdefault("SHARP", "0.00390625 0.00390625"); 
import full, fast; from full import T, nat, npl; from pathlib import Path
npl.WEATHER_PATH = Path("/scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt"); dev = torch.device("cuda"); torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"])); R = "/scratch/pawsey0364/txs156/OM2-emulator/"
grid, norm, step, ice, joint, losses, mask, area = full.build(dev); c = step.coupler; A = c.cell_area.double().cpu(); g = netCDF4.Dataset(fast.baro.GRID); cells = torch.as_tensor(np.asarray(grid.ocean_cells))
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
y = int(date[:4]); d0 = full.day_of(date); data = full.Data(range(y, y + 1), grid, norm, dev); tables = npl.GridTables(grid, dev); d = torch.tensor([d0]); N = 8
class Loader:
    def __init__(self): self.data, self.tables, self.device = data, tables, dev
    def request(self, days): self.days = torch.as_tensor(days)
    def get(self): return T.JointLoader.finish(self, {k: v.to(dev) for k, v in self.data.day_host(self.days).items()})
import surface
# oortest (v16, 2026-12-22): one out-of-range training window as full.py runs it (two members, every day with its
# gradient, mixed precision), eager: the term each day, finite gradients; argv[3] the weights (a run's snapshot or "fresh")
if sys.argv[3] != "fresh":
    s = torch.load(R + "native/" + sys.argv[3], map_location="cpu", weights_only=False); step.network.load_state_dict(s["network"]); ice.unet.load_state_dict(s["ice"])
joint.core = joint._core; joint.top = surface.budget; ld = Loader(); gen = torch.Generator().manual_seed(int(sys.argv[4]) if len(sys.argv) > 4 else 0)
lon = F("geolon_t").view(-1)[cells]
oor = fast.oor_patches(la, lon, mask, c.to_grid, 1, gen, dev)
print(f"OORTEST patch: SST |z| max {float(oor[:, 0].abs().max()):.1f}, SSS |z| max {float(oor[:, 1].abs().max()):.1f}; cells beyond {fast.OOR_C}: {int((oor.abs() > fast.OOR_C).sum())}", flush=True)
d2 = d.repeat_interleave(2); fast.OOR_LOG.clear()
gl, every = fast.window(joint, data, ld, d2, 3, set(range(3)), losses, mask, area, dev, 2, backward=lambda l: l.backward(), pool=True, oor=oor.repeat_interleave(2, 0))
gr = [torch.cat([w.grad.flatten().double().cpu() for w in n_.parameters() if w.grad is not None]) for n_ in (step.network, ice.unet)]
print(f"OORTEST terms by day {[round(x, 5) for x in fast.OOR_LOG]}; window loss {float(gl):.4f}; every {every.tolist()}", flush=True)
print(f"OORTEST gradient ocean {float(gr[0].norm()):.4g} finite {bool(torch.isfinite(gr[0]).all())}; ice {float(gr[1].norm()):.4g} finite {bool(torch.isfinite(gr[1]).all())}", flush=True)
