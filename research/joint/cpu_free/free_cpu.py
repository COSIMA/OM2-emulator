"""free runs of every version on CPU (2026-12-18): CODE (research/<code>) with the weights native/<RUN_NAME>/best.pt, the
test period from 2005-02-01 for DAYS days (3660, 10 years; stops at a blow-up) in that version's own free_run, its output
in native/cpu_free/<RUN_NAME> (not the run's own dir), resumable (state every 30 days, FREE_FROM=last). At the end the
final day's ocean fields (the day before a blow-up, else the last day) and ACCESS-OM2's for the same day: final.pt"""
import os, sys, numpy as np, torch
R = "/scratch/pawsey0364/txs156/OM2-emulator/"; CODE, NAME = os.environ["CODE"], os.environ["RUN_NAME"]
sys.path.insert(0, R + "research/" + CODE); os.chdir(R + "research/" + CODE)
torch.Tensor.pin_memory = lambda self, *a, **k: self
torch.cuda.get_rng_state = lambda *a, **k: torch.get_rng_state()
torch.cuda.set_rng_state = lambda s, *a, **k: torch.set_rng_state(s.cpu())
import full; from pathlib import Path
T, npl = full.T, full.npl
if hasattr(npl, "WEATHER_PATH"):
    npl.WEATHER_PATH = Path(R + "cache/coupler_weather_all_v1.pt")
dev = torch.device("cpu"); torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "64")))
OUT = Path(R + "native/cpu_free/" + os.environ.get("OUT_NAME", NAME)); OUT.mkdir(parents=True, exist_ok=True); full.RUN = OUT
class Loader:
    def __init__(self, data, tables, device=None): self.data, self.tables, self.device = data, tables, dev
    def request(self, days): self.days = torch.as_tensor(days)
    def get(self): return T.JointLoader.finish(self, self.data.day_host(self.days))
if (OUT / "final.pt").exists():
    print(f"CPUFREE {NAME} already done", flush=True); sys.exit()
grid, norm, step, ice, joint, *_ = full.build(dev)
if hasattr(joint, "_core"):
    joint.core = joint._core
s = torch.load(R + f"native/{NAME}/best.pt", map_location="cpu", weights_only=False)
step.network.load_state_dict(s["network"]); ice.unet.load_state_dict(s["ice"])
print(f"CPUFREE {NAME} ({CODE}) best.pt epoch {s.get('epoch')}", flush=True)
if any(OUT.glob("state_test_*.pt")):
    os.environ["FREE_FROM"] = "last"
a = full.day_of(full.TEST[0]); days = torch.arange(a, a + int(os.environ.get("DAYS", 3660)))
years = range(int(full.TEST[0][:4]) - 1, int(full.TEST[1][:4]) + 1)
data = full.Data(years, grid, norm, dev)
# the final days' ocean fields, the same way in every version: each step's physical fields (c.physical, as free_run
# averages them into its daily means) kept for the last 2 days
# (counted by calls, 16 a day: v3/v4 pass the day's first step as every step's)
first = max([int(q.stem.rsplit("_", 1)[1]) for q in OUT.glob("state_test_*.pt")] or [0])
c = step.coupler; ring = []; ring_n = []; K = type(c); _phys = K.physical           # on the class: free_run's coupler (joint.step.coupler) may be another instance
def physical(self, x, steps, *more, **kw):
    y = _phys(self, x, steps, *more, **kw)
    if more or kw:                       # the state's own conversions (v3/v4's ice inputs), not free_run's daily sums
        return y
    ring.append((len(ring_n), y.detach().float().cpu())); ring_n.append(0); del ring[:-2 * full.nat.STEPS_PER_DAY]
    return y
K.physical = physical
full.free_run(joint, data, Loader(data, npl.GridTables(grid, dev)), dev, days, "test")
# the final day: the last whole day whose 16 steps are all finite
# the last 16 calls are the last day free_run ran (its daily rows' last), the 16 before the day before (v3/v4 call
# physical 16 more times at the start)
S = full.nat.STEPS_PER_DAY; byday = {}; last = int(torch.load(OUT / "free_test.pt", weights_only=False)["rows"][-1]["day"])
for k in range(len(ring) // S):
    byday[last - k] = [y for _, y in ring[len(ring) - (k + 1) * S: len(ring) - k * S]]
ok = [d for d, ys in byday.items() if len(ys) == S and all(torch.isfinite(y).all() for y in ys)]
print("CPUFREE ring:", {d: (len(ys), [bool(torch.isfinite(y).all()) for y in ys][:3], tuple(ys[0].shape)) for d, ys in byday.items()}, flush=True)
dd = max(ok); oc = torch.stack(byday[dd]).mean(0)[0]
day_n = int(dd - int(days[0])) + 1; blew = (OUT / "diag_test.pt").exists()
how = f"blew up on day {day_n + 1}" if blew else f"ran all {day_n} days"
mean, std = c.normalisation.state(torch.tensor([dd * S + S // 2]))
acc = (data.day_z(torch.tensor([dd])).double() * std + mean)[0].float()
torch.save({"name": NAME, "code": CODE, "epoch": s.get("epoch"), "day": day_n, "date": str(np.datetime64("1970-01-01") + np.timedelta64(int(dd), "D")),
            "how": how, "emulator": oc, "access": acc}, OUT / "final.pt")
print(f"CPUFREE {NAME} done: {how}; final day {day_n} ({dd})", flush=True)
