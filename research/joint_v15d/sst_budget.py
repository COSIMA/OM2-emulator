"""what holds sea water near 0 C under thick ice: the change of SST in one step, day 30 of a training window (epoch 16 of v6's new loss): the network's, the fluxes', by cell group"""
import os, sys, types, numpy as np, torch
torch.Tensor.pin_memory = lambda self, *a, **k: self
import full, fast; from full import T, nat, npl; from pathlib import Path
npl.WEATHER_PATH = Path("/scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt"); dev = torch.device("cpu"); torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"])); V6 = T.ROOT / "native"
class Loader:
    def __init__(self, data, tables): self.data, self.tables, self.device = data, tables, dev
    def request(self, days): self.days = torch.as_tensor(days)
    def get(self): return T.JointLoader.finish(self, self.data.day_host(self.days))
grid, norm, step, ice, joint, losses, mask, area = full.build(dev); joint.core = joint._core
s = torch.load(V6 / "joint_v6_wavelet/snapshots/epoch_016.pt", map_location="cpu", weights_only=False); step.network.load_state_dict(s["network"]); ice.unet.load_state_dict(s["ice"])
w0 = int(os.environ["WIN"]); q = torch.load(V6 / f"joint_v6_wavelet_windows_016/state_win{w0}_30.pt", map_location="cpu", weights_only=False); day = w0 + 30; y = 1970 + int(day / 365.2425)
data = full.Data(range(y, y + 1), grid, norm, dev); loader = Loader(data, npl.GridTables(grid, dev)); c = step.coupler; tm = np.flatnonzero(np.load("vbound/tmask.npy").ravel())
lat = torch.from_numpy(np.radians(0) + (tm // 360).astype(float)); days = torch.tensor([day]); bag = []
def prof(frame, event, arg):
    if event == "return" and frame.f_code.co_name == "_ocean": bag.append({k: v.detach().clone() for k, v in frame.f_locals.items() if torch.is_tensor(v)} )
def run(kind):
    if kind == "emulator": last2, i2, fr, pa, eta2 = q["last2"], torch.cat([q["ice_prev"], q["ice_cur"]], 1), q["frazil"], q["parts"], q["eta2"]
    else: last2 = data.true_start(days, c.to_grid).last2; i2, fr, pa = data.ice_start(days, dev); eta2 = data.eta_start(days, c.to_grid)
    ip, ic, carry = i2[:, :18], i2[:, 18:], None; loader.request(days); D = loader.get(); bag.clear(); torch.manual_seed(5); sys.setprofile(prof)
    with torch.no_grad():
        for k in range(16):
            p, inew, pa_new, split, fr = joint(last2, eta2, ip, ic, pa, fr, T.npl.step_inputs(D, k), carry); carry = joint.carry
            last2 = torch.cat([last2[:, 6:], p[:, :6].float()], 1); eta2 = torch.cat([eta2[:, 1:], p[:, 6:7].float()], 1); ip, ic, pa = ic, inew, pa_new
    sys.setprofile(None); out = []
    for b in bag:
        m, sd = b["mean_all"], b["std_all"]; mb, sb = b["mean_b"], b["std_b"]; z0 = c.at_ocean(b["latest"][:, [2]]).double()[0, 0]; dz = c.at_ocean(b["output"][:, [2]]).double()[0, 0] * float(c.normalisation.tendency_std[2])
        start = z0 * sb[0, 2] + mb[0, 2]; clim = z0 * sd[0, 2] + m[0, 2] - start; net = dz * sd[0, 2]; end = b["sst"][0]
        out.append(torch.stack([start, clim, net, end - start - clim - net, b["h"][0], b["fluxes"][0, 0].double(), b["flux_mean_all"][0, 0].double(), m[0, 2], sd[0, 2]]))
    return torch.stack(out).mean(0), ic[0, :5].sum(0), ic
res = {k: run(k) for k in ("emulator", "ACCESS start")}; e, a = res["emulator"], res["ACCESS start"]
groups = {"bad (Southern, ice > .5, emulator SST 1 C+ above ACCESS's)": (torch.from_numpy(tm // 360) < 100) & (e[1] > .5) & (e[0][0] - a[0][0] > 1), "good (Southern, ice > .5, within .2 C)": (torch.from_numpy(tm // 360) < 100) & (e[1] > .5) & ((e[0][0] - a[0][0]).abs() < .2)}
for g, k in groups.items():
    print(f"window {w0} day 31, {g}: {int(k.sum())} cells")
    for n, r in res.items():
        r = r[0][:, k]; med = lambda v: float(v.median()); print(f"   {n:13s} SST {med(r[0]):+.2f} C (normal {med(r[7]):+.2f}, std {med(r[8]):.2f}) | change, C/day: network {16 * med(r[2]):+.3f}, fluxes+limits {16 * med(r[3]):+.3f}, season {16 * med(r[1]):+.4f} | h {med(r[4]):.0f} m; heat flux {med(r[5]):+.0f} W/m2 (its normal {med(r[6]):+.0f})", flush=True)
