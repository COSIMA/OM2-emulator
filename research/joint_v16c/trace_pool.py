"""CELLS="j,i;j,i": at these, by day, the parts of the change of SSS and SST instead. Else: where and how a short rollout first goes wrong: SNAP (weights) from START (date), DAYS; each day the 3 cells furthest beyond their spread in each variable, and every step of the day a cell first passes STOP_Z: python trace_blowup.py"""
import os, sys, numpy as np, torch
torch.Tensor.pin_memory = lambda self, *a, **k: self
import full, fast; from full import T, nat, npl; from pathlib import Path
npl.WEATHER_PATH = Path("/scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt"); dev = torch.device("cpu"); torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
class Loader:
    def __init__(self, data, tables): self.data, self.tables, self.device = data, tables, dev
    def request(self, days): self.days = torch.as_tensor(days)
    def get(self): return T.JointLoader.finish(self, self.data.day_host(self.days))
grid, norm, step, ice, joint, losses, mask, area = full.build(dev); joint.core = joint._core; c = step.coupler
s = torch.load(os.environ["SNAP"], map_location="cpu", weights_only=False); step.network.load_state_dict(s["network"]); ice.unet.load_state_dict(s["ice"])
day0 = full.day_of(os.environ["START"]); y = int(os.environ["START"][:4]); data = full.Data(range(y, y + 1), grid, norm, dev); loader = Loader(data, npl.GridTables(grid, dev)); tm = np.flatnonzero(np.load("vbound/tmask.npy").ravel())
lim = c.at_ocean(losses[1][7].limit)[0]; names = ("heat", "salt", "SST", "SSS", "u", "v", "eta"); torch.manual_seed(int(os.environ.get("SEED", 11))); d = torch.tensor([day0])
last2 = data.true_start(d, c.to_grid).last2; i2, fr, pa = data.ice_start(d, dev); eta2 = data.eta_start(d, c.to_grid); ip, ic, carry = i2[:, :18], i2[:, 18:], None
if os.environ.get("POOL_STATE"):     # from a drifted pool state instead of ACCESS-OM2's (its START its date)
    q_ = torch.load(os.environ["POOL_STATE"], map_location="cpu", weights_only=False); last2, eta2, ip, ic, pa, fr = (q_[k][:1].float() if k in ("last2", "eta2") else q_[k][:1] for k in ("last2", "eta2", "ice_prev", "ice_cur", "parts", "frazil"))
cells = [int(np.flatnonzero(tm == int(a) * 360 + int(b))[0]) for a, b in (x.split(",") for x in os.environ.get("CELLS", "").split(";") if x)]; bag = []
def prof(frame, event, arg):
    if event == "return" and frame.f_code.co_name == "_ocean":
        b = frame.f_locals; m, sd, mb, sb = b["mean_all"], b["std_all"], b["mean_b"], b["std_b"]; row = []
        for v, e in ((3, b["sss"]), (2, b["sst"])):
            z0 = c.at_ocean(b["latest"][:, [v]]).double()[0, 0]; s0 = z0 * sb[0, v] + mb[0, v]; cl = (m[0, v] - mb[0, v]) + z0 * (sd[0, v] - sb[0, v]); nt = c.at_ocean(b["output"][:, [v]]).double()[0, 0] * float(c.normalisation.tendency_std[v]) * sd[0, v]
            row += [s0, 16 * cl, 16 * nt, 16 * (e[0] - s0 - cl - nt)]
        row += [1e6 * b["fluxes"][0, 1].double(), 1e6 * b["flux_mean_all"][0, 1].double(), 1e6 * b["fluxes"][0, 4].double(), 1e6 * b["flux_mean_all"][0, 4].double(), b["h"][0], m[0, 3]]; bag.append(torch.stack([r.double() for r in row])[:, cells])
with torch.no_grad():
    for day in range(int(os.environ.get("DAYS", 40))):
        loader.request(d + day); D = loader.get(); zs = []; bag.clear(); sys.setprofile(prof if cells else None)
        for k in range(16):
            p, inew, pn, split, fr = joint(last2, eta2, ip, ic, pa, fr, T.npl.step_inputs(D, k), carry); carry = joint.carry
            last2 = torch.cat([last2[:, 6:], p[:, :6].float()], 1); eta2 = torch.cat([eta2[:, 1:], p[:, 6:7].float()], 1); ip, ic, pa = ic, inew, pn; zs.append(c.at_ocean(p.float())[0])
        sys.setprofile(None)
        if cells:
            r = torch.stack(bag).mean(0); ts = data.day_z(d + day)[0]; sm, ss = norm.state(torch.tensor([(day0 + day) * 16 + 8]))
            for q, g in enumerate(cells):
                r_ = [float(x) for x in r[:, q]]; I = ic[0, :, g]; print(f"day {day + 1} ({tm[g] // 360},{tm[g] % 360}) SSS {r_[0]:.2f} (ACCESS {float(ts[3, g] * ss[0, 3, g] + sm[0, 3, g]):.2f}, normal {r_[13]:.2f}) a day: season {r_[1]:+.3f} network {r_[2]:+.3f} fluxes {r_[3]:+.3f} | SST {r_[4]:.2f} (ACCESS {float(ts[2, g] * ss[0, 2, g] + sm[0, 2, g]):.2f}) network {r_[6]:+.3f} fluxes {r_[7]:+.3f} | water {r_[8]:.0f} (normal {r_[9]:.0f}) salt {r_[10]:.0f} ({r_[11]:.0f}) mg/m2/s, h {r_[12]:.0f} m, river {int(joint.river[g])}, depth {float(joint.ht[g]):.0f}, ice {float(I[:5].sum()):.2f} vol {float(I[5:10].sum()):.2f}", flush=True)
            continue
        zs = torch.stack(zs); tz = torch.cat([data.day_z(d + day), data.eta_day_z(d + day)[:, None]], 1)[0]; x = (zs.mean(0) - tz).abs() - lim
        print(f"day {day + 1}:", "; ".join(f"{n} {int((x[v] > 0).sum())}: " + " ".join(f"({tm[q] // 360},{tm[q] % 360}) {float(zs[:, v, q].mean()):+.0f}/{float(tz[v, q]):+.0f}" for q in x[v].topk(3).indices.tolist() if x[v, q] > 0) for v, n in enumerate(names) if (x[v] > 0).any()), flush=True)
        worst = zs[:, :6].abs().amax((0, 2)); big = int(worst.argmax())
        if not torch.isfinite(zs).all() or worst.max() > 150:
            bad = (~torch.isfinite(zs)).any(0).any(0) | (zs.abs().amax((0, 1)) > 150); k0 = int((~(zs.abs().amax((1, 2)) < 60)).nonzero()[0, 0]); q = int(torch.nan_to_num(zs[k0], nan=1e9).abs().amax(0).argmax())
            print(f"   blew up: first step {k0}, cell ({tm[q] // 360},{tm[q] % 360}) depth {float(joint.ht[q]):.0f} m; heat salt SST SSS u v eta by step:"); [print("   ", k, [round(float(v), 1) for v in zs[k, :, q]]) for k in range(16)]; break
