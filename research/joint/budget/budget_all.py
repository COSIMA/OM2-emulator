"""Budget traces of every variable (2026-12-18): from a pool state (POOL_STATE, weights SNAP, the code of VERSION, e.g.
joint_v9), day by day to the run's blow-up, at CELL "j,i": each day's change of each variable split into its parts, the
emulator against ACCESS-OM2, and at the end which part moved each variable furthest from ACCESS-OM2.
  column heat, salt: surface fluxes, climatology part, river mouth, global correction, network (before / after the bound),
                     frazil floor (v10)
  SST, SSS:          seasonal part (the normal's change), network, surface flux over the mixing depth, pull to the normal
                     (SSS), river mixing (SSS), freezing / zero clamp
  u, v:              seasonal part, network, the corner mask (land)
  eta:               network
  ice area, volume:  the day's change, CICE's; the ocean's frazil and the heat the ice takes (bottom and side melt)"""
import os, sys, numpy as np, torch
V = os.environ.get("VERSION", "joint_v9"); R = "/scratch/pawsey0364/txs156/OM2-emulator/"
sys.path.insert(0, R + "research/" + V); os.chdir(R + "research/" + V)
torch.Tensor.pin_memory = lambda self, *a, **k: self
import full, fast; from full import T, nat, npl; from pathlib import Path
from train import icep
npl.WEATHER_PATH = Path(R + "cache/coupler_weather_all_v1.pt"); dev = torch.device("cpu"); torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
class Loader:
    def __init__(self, data, tables): self.data, self.tables, self.device = data, tables, dev
    def request(self, days): self.days = torch.as_tensor(days)
    def get(self): return T.JointLoader.finish(self, self.data.day_host(self.days))
grid, norm, step, ice, joint, losses, mask, area = full.build(dev); joint.core = joint._core; c = step.coupler
tm = np.flatnonzero(np.load("vbound/tmask.npy").ravel()); W = grid.mask.shape[1]
j0, i0 = map(int, os.environ["CELL"].replace(":", ",").split(","))      # "j:i" too (sbatch --export splits on commas)
n = int(np.flatnonzero(tm == j0 * W + i0)[0])
s = torch.load(os.environ["SNAP"], map_location="cpu", weights_only=False); step.network.load_state_dict(s["network"]); ice.unet.load_state_dict(s["ice"])
q = torch.load(os.environ["POOL_STATE"], map_location="cpu", weights_only=False)
st = Path(os.environ["POOL_STATE"]).stem.split("_"); date, age = int(st[0][1:]), int(st[1][1:])
y = int(str(np.datetime64("1970-01-01") + np.timedelta64(date, "D"))[:4])
data = full.Data(range(y, min(y + 2, 2004)), grid, norm, dev); loader = Loader(data, npl.GridTables(grid, dev))
last2, eta2, ip, ic, pa, fr = (q[k][:1].float() if k in ("last2", "eta2") else q[k][:1] for k in ("last2", "eta2", "ice_prev", "ice_cur", "parts", "frazil"))
S_ = nat.STEP_SECONDS; parts = {}
def add(key, x):
    parts[key] = parts.get(key, 0.0) + float(x)
def prof(frame, event, arg):
    if event != "return":
        return
    b = frame.f_locals
    if frame.f_code.co_name == "_ocean":
        lat_ = b["latest"]; out = b["output"]; sc = c.normalisation.tendency_std.double()
        z0 = c.at_ocean(lat_.float()).double()[0, :, n]; ma, sa, mb, sb = b["mean_all"][0, :, n], b["std_all"][0, :, n], b["mean_b"][0, :, n], b["std_b"][0, :, n]
        net = c.at_ocean(out[:, :6].float()).double()[0, :, n] * sc[:6] * sa[:6]
        season = (ma[:6] - mb[:6]) + z0 * (sa[:6] - sb[:6])
        # SST
        sst1 = z0[2] * sb[2] + mb[2] + season[2] + net[2]
        h = b["h"][0, n]; heat = b["heat"][0, n]; water, wm = b["water"][0, n], b["water_mean"][0, n]
        f_sst = S_ * (heat / fast.CP0_MOM - (sst1 * water - ma[2] * wm)) / (nat.RHO0 * h)
        sa_ = sst1 + f_sst; mx_ = 0.0
        if "r_mix" in b:            # v10's shallow-column mixing towards the column (+ its usual gap, from 2026-12-19)
            r_ = b["r_mix"][n] if b["r_mix"].dim() == 1 else b["r_mix"][0, n]; tgt = b["t_column"][0, n] + (joint.sst_gap[b["month"][0], n] if hasattr(joint, "sst_gap") else 0)
            mx_ = (sa_ + r_ * tgt) / (1 + r_) - sa_
        add("SST seasonal", season[2]); add("SST network", net[2]); add("SST surface flux", f_sst); add("SST column mixing", mx_); add("SST freezing clamp", b["sst"][0, n] - sa_ - mx_)
        # SSS
        s1 = z0[3] * sb[3] + mb[3] + season[3] + net[3]
        f_sss = S_ * (b["salt"][0, n] - (s1 * water - ma[3] * wm)) * b["s_rate"][0, n] / nat.RHO0; s2 = s1 + f_sss
        sp = b["s_pull"][0, n]; s3 = (s2 + sp * ma[3]) / (1 + sp); mx = b["mix"][0, n]; s4 = (s3 + mx * b["s_mean"][0, n]) / (1 + mx)
        add("SSS seasonal", season[3]); add("SSS network", net[3]); add("SSS surface flux", f_sss); add("SSS pull to normal", s3 - s2); add("SSS river mixing", s4 - s3); add("SSS zero clamp", b["sss"][0, n] - s4)
        # columns
        raw = c.at_ocean(step.faces(out[:, nat.COLUMNS], out[:, nat.FACES], c.to_grid(b["cell_scale"])))[0, :, n] / b["area"][n]
        lim = c.at_ocean(b["transported"])[0, :, n] / b["area"][n]
        clim = (b["mean"] - b["mean_before"] - S_ * b["flux_mean"])[0, :, n]; mo = (-S_ * (b["col_fluxes"].double() - b["flux_mean"]) * step.mouth)[0, :, n]
        corr = b["prescribed"][0, :, n] - clim - mo
        floor = b["short"][0, n] if "short" in b else 0.0
        for k, name in ((0, "heat"), (1, "salt")):
            g = 1e-9 if k == 0 else 1.0
            add(f"{name} surface fluxes", g * S_ * b["col_fluxes"][0, k, n]); add(f"{name} climatology", g * clim[k]); add(f"{name} river mouth", g * mo[k])
            add(f"{name} global correction", g * corr[k]); add(f"{name} network (no bound)", g * raw[k]); add(f"{name} bound's trim", g * (lim[k] - raw[k]))
        add("heat frazil floor", 1e-9 * floor)
        # u, v: the network's change and the corner mask
        uv1 = z0[4:6] * sb[4:6] + mb[4:6] + season[4:6] + net[4:6]
        uvf = c.at_ocean(b["uv_z"].float()).double()[0, :, n] * sa[4:6] + ma[4:6]
        for k, name in ((0, "u"), (1, "v")):
            add(f"{name} seasonal", season[4 + k]); add(f"{name} network", net[4 + k]); add(f"{name} corner mask", uvf[k] - uv1[k])
        add("eta network (z)", float(joint.eta_norm.tend) * float(c.at_ocean(out[:, 8:9].float())[0, 0, n]))
    elif frame.f_code.co_name == "_core":
        for k, name in (("frazil_prev", "ice: ocean's frazil (W/m2, mean)"), ("taken", "ice: heat the ice takes (W/m2, mean)")):
            if k in b and torch.is_tensor(b[k]):
                add(name, float(b[k].flatten()[n]) / nat.STEPS_PER_DAY if b[k].numel() > n else 0.0)
names = ("heat", "salt", "SST", "SSS", "u", "v"); G = {"heat": 1e-9}
print(f"BUDGET {V} {os.environ['POOL_STATE']} (day {age} of its run), weights {os.environ['SNAP']}, cell ({j0},{i0}) depth {float(joint.ht[n]):.0f} m, "
      f"SSS river mixing {int(joint.river[n])}, column river mouth {float(step.mouth.flatten()[n] if step.mouth.numel() > 1 else step.mouth):.0f}; heat GJ/m2, salt kg/m2, SST C, SSS psu, u v m/s", flush=True)
total, carry, d = {}, None, torch.tensor([date])
with torch.no_grad():
    for day in range(int(os.environ.get("DAYS", 14))):
        loader.request(d + day); D = loader.get(); parts.clear(); sys.setprofile(prof)
        a0, v0 = float(ic[0, icep.A, n].sum()), float(ic[0, icep.V, n].sum())
        for k in range(16):
            p, inew, pn, split, fr = joint(last2, eta2, ip, ic, pa, fr, T.npl.step_inputs(D, k), carry); carry = joint.carry
            last2 = torch.cat([last2[:, 6:], p[:, :6].float()], 1); eta2 = torch.cat([eta2[:, 1:], p[:, 6:7].float()], 1); ip, ic, pa = ic, inew, pn
        sys.setprofile(None)
        if not torch.isfinite(p).all():
            print(f"day {age + day + 1}: non-finite (cell finite: {bool(torch.isfinite(c.at_ocean(p.float())[0, :, n]).all())})", flush=True); break
        sm, ss = norm.state(torch.tensor([(date + day) * 16 + 15]))
        emu = c.at_ocean(p[:, :6].float()).double()[0, :, n] * ss[0, :, n] + sm[0, :, n]
        acc = data.day_z(d + day)[0, :, n].double() * ss[0, :, n] + sm[0, :, n]
        ti = D["ice_truth"][0]
        print(f"day {age + day + 1}: " + "; ".join(f"{nm} {float(emu[k]) * G.get(nm, 1):.4g} (ACCESS {float(acc[k]) * G.get(nm, 1):.4g})" for k, nm in enumerate(names))
              + f"; ice area {float(ic[0, icep.A, n].sum()):.3f} (CICE {float(ti[icep.A, n].sum()):.3f}, day's change {float(ic[0, icep.A, n].sum()) - a0:+.3f}), volume {float(ic[0, icep.V, n].sum()):.3f} m (CICE {float(ti[icep.V, n].sum()):.3f})", flush=True)
        for nm in names:
            ks = [k for k in parts if k.startswith(nm + " ")]
            print(f"    {nm:5s} " + ", ".join(f"{k[len(nm) + 1:]} {parts[k]:+.4g}" for k in ks), flush=True)
            for k in ks:
                total[k] = total.get(k, 0.0) + parts[k]
        print("    other " + ", ".join(f"{k} {v:+.4g}" for k, v in parts.items() if not any(k.startswith(nm + " ") for nm in names)), flush=True)
print("SUMMARY: the largest parts over the trace, per variable", flush=True)
for nm in names:
    ks = sorted([k for k in total if k.startswith(nm + " ")], key=lambda k: -abs(total[k]))
    print(f"  {nm:5s} " + ", ".join(f"{k[len(nm) + 1:]} {total[k]:+.4g}" for k in ks[:4]), flush=True)
