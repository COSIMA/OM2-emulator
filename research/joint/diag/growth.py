"""Where does the coupled emulator amplify small departures? Twin free runs of DAYS days: row 0 a control, row 1 the
same with N(0, EPS) z noise added to all 6 ocean fields at every wet cell; rows 2-3 the same pair with CICE's ice-ocean
stress prescribed (no ice-stress feedback). Every row gets the same network noise, so twins differ only by the
perturbation. START=true: ACCESS-OM2 / CICE's state on 2005-02-01; START=<state file> (a free run's state, e.g.
state_test_540.pt): the drifted state the free run reached. Each 5 days: rms twin difference (z, 6 fields) by
latitude band, relative to day 0, and the share of cells grown >10x; maps saved to growth_<tag>.pt."""
import os, sys, numpy as np, torch
os.environ.setdefault("MODE", "eval")
sys.path.insert(0, "/scratch/pawsey0364/txs156/OM2-emulator/research/joint")
import full as F, train as T
from train import nat, npl, icep

EPS, DAYS = 0.1, int(os.environ.get("DAYS", "60"))
START = os.environ.get("START", "true")
device = torch.device("cuda", 0)
torch.cuda.set_device(device)
torch.manual_seed(0)


def same_noise(self, x, mask):
    noise = torch.randn(1, T.NOISE_CHANNELS, *x.shape[-2:], device=x.device, dtype=x.dtype).expand(x.shape[0], -1, -1, -1)
    return self.unet(torch.cat([x, noise], 1).contiguous(memory_format=torch.channels_last), mask)


import fast
fast.FastJoint.noise = staticmethod(lambda B, H, W, device: torch.randn(1, T.NOISE_CHANNELS, H, W, device=device).expand(B, -1, -1, -1))
grid, normalisation, step, ice, joint, *_ = F.build(device)
s = torch.load(F.RUN / "best.pt", map_location=device, weights_only=False)
print(f"weights: epoch {s['epoch']}; start: {START}", flush=True)
T.load_noisy(step.network.tendency_network, {k[len("tendency_network."):]: v for k, v in s["network"].items()})
T.load_noisy(ice.unet, s["ice"])
c = step.coupler
H, W = grid.mask.shape
ocean = torch.as_tensor(grid.mask.astype(bool), device=device)
lat = torch.as_tensor(np.broadcast_to(grid.latitude[:, None], (H, W)).copy(), device=device)
bands = {"Arctic >60N": lat > 60, "N 30-60": (lat > 30) & (lat <= 60), "tropics": lat.abs() <= 30,
         "S 30-60": (lat < -30) & (lat >= -60), "Antarctic <60S": lat < -60}
bands = {k: v & ocean for k, v in bands.items()}
B = 4
d0 = F.day_of("2005-02-01")
SPIN = int(START.split(":")[1]) if START.startswith("day:") else 0
if START == "true" or SPIN:
    days = torch.full((B,), d0)
    data = F.Data([2004, 2005], grid, normalisation, device)
    memory = data.true_start(days, c.to_grid)
    l2, frazil, parts = data.ice_start(days, device)
    ice_prev, ice_cur = l2[:, :18], l2[:, 18:]
else:
    st = torch.load(F.RUN / START, map_location=device, weights_only=False)
    days = torch.full((B,), d0 + st["day"])
    yr = int(str(np.datetime64(f"{nat.FIRST_YEAR}-01-01") + np.timedelta64(int(days[0]), "D"))[:4])
    data = F.Data([yr - 1, yr], grid, normalisation, device)
    rep = lambda x: x.repeat(B, *[1] * (x.dim() - 1)) if torch.is_tensor(x) and x.dim() > 0 else x
    m = st["memory"]
    memory = type(m)(rep(m.last2), rep(m.ring), rep(m.day_sum), m.phase)
    ice_prev, ice_cur, parts, frazil = (rep(st[k]) for k in ("ice_prev", "ice_cur", "parts", "frazil"))
print("start day", int(days[0]), flush=True)
loader = T.JointLoader(data, npl.GridTables(grid, device), device)
yr = int(str(np.datetime64(f"{nat.FIRST_YEAR}-01-01") + np.timedelta64(int(days[0]), "D"))[:4])
stT = torch.load(T.ROOT / "ice" / f"strocnT_{yr}.pt", weights_only=False, mmap=True)["strocnT"]
y0 = nat.year_start_step(yr)
if SPIN:        # the free run's own drift first, in the twin loop below with every row identical until day SPIN
    yr = int(str(np.datetime64(f"{nat.FIRST_YEAR}-01-01") + np.timedelta64(int(days[0]) + SPIN, "D"))[:4])
    stT = torch.load(T.ROOT / "ice" / f"strocnT_{yr}.pt", weights_only=False, mmap=True)["strocnT"]
    y0 = nat.year_start_step(yr)
noise = torch.randn(1, 6, H, W, device=device) * EPS * ocean
def kick(memory):
    last2 = memory.last2.clone()
    for r in (1, 3):
        last2[r, :6] += noise[0].to(last2.dtype); last2[r, 6:] += noise[0].to(last2.dtype)
    memory.last2 = last2
    return memory


if not SPIN:
    memory = kick(memory)
off = torch.zeros(4, dtype=torch.bool, device=device)
on = torch.tensor([False, False, True, True], device=device)
rms = lambda d, m: float(d[:, m].pow(2).mean().sqrt())
d_init = noise[0]
print(f"{'day':>4} {'':8}" + "".join(f"{k:>15s}" for k in bands) + f"{'>10x cells':>12s}", flush=True)
maps = {}
loader.request(days)
with torch.no_grad():
    for t in range(SPIN + DAYS):
        day = t - SPIN
        di = loader.get()
        if t + 1 < SPIN + DAYS:
            loader.request(days + t + 1)
        if SPIN and t == SPIN:
            print(f"spun up {SPIN} days; rows identical: {bool((memory.last2[0] == memory.last2[1]).all())}", flush=True)
            memory = kick(memory)
        if day < 0:
            if (t + 1) % 30 == 0:
                print(f"spin day {t + 1}", flush=True)
        prescribed = on if day >= 0 else off
        blocks = memory.ring.unflatten(1, (2, nat.MEMORY_BLOCK_DAYS)).mean(2)
        for k in range(nat.STEPS_PER_DAY):
            inputs = npl.step_inputs(di, k)
            rows = (inputs["steps"][:1] - 1 - y0).clamp(0, len(stT) - 1).cpu()
            a = ice_cur[:, icep.A].sum(1).clamp(0, 1).float()
            cice = a[:, None] * stT[rows].to(device).float()
            parts = parts.clone()
            parts[:, 4:6] = torch.where(prescribed[:, None, None], cice, parts[:, 4:6].float()).to(parts.dtype)
            with torch.autocast("cuda", dtype=torch.float16):
                pred, ice_new, parts, _, frazil = joint(memory.last2, blocks, ice_prev, ice_cur, parts, frazil, inputs)
            memory = memory.advance(pred.float(), inputs["steps"], c)
            ice_prev, ice_cur = ice_cur, ice_new
        if day >= 0 and ((day + 1) % 5 == 0 or day < 2):
            z = memory.last2[:, -6:].float()
            for lab, (r, ctl) in (("coupled", (1, 0)), ("CICE str", (3, 2))):
                d = (z[r] - z[ctl]).nan_to_num(1e6)
                cell = d.pow(2).mean(0).sqrt() / d_init.pow(2).mean(0).sqrt().clamp(min=1e-6)
                grown = float((cell[ocean] > 10).float().mean())
                print(f"{day + 1:4d} {lab:8}" + "".join(f"{rms(d, m) / rms(d_init, m):15.2f}" for m in bands.values())
                      + f"{100 * grown:11.2f}%", flush=True)
                if (day + 1) in (10, 30, 60):
                    maps[f"{lab}_{day + 1}"] = cell.cpu()
tag = START.replace(":", "").replace(".pt", "")
torch.save(maps, F.RUN / f"growth_{tag}.pt")
