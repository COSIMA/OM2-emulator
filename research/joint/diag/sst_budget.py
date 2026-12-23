"""Which term keeps the bounded free run's SST cold: the step's SST (SSS) change split into the network's tendency,
the surface-flux anomaly into the mixed layer, the tie to the column, and the clamps (fast.FastJoint._ocean, eager,
self.diag), summed over DAYS days and averaged by latitude band, in K (psu) a day; with the SST anomaly from the
normalisation's mean. START=true (ACCESS-OM2's state on 2005-02-01) or a saved state (state_test_2550.pt)."""
import os, sys, numpy as np, torch
os.environ.setdefault("MODE", "eval")
sys.path.insert(0, "/scratch/pawsey0364/txs156/OM2-emulator/research/joint")
import full as F, train as T
from train import nat, npl, icep
DAYS, START = int(os.environ.get("DAYS", "30")), os.environ.get("START", "true")
device = torch.device("cuda", 0); torch.cuda.set_device(device); torch.manual_seed(0)
grid, normalisation, step, ice, joint, *_ = F.build(device)
s = torch.load(F.RUN / "best.pt", map_location=device, weights_only=False)
T.load_noisy(step.network.tendency_network, {k[len("tendency_network."):]: v for k, v in s["network"].items()})
T.load_noisy(ice.unet, s["ice"])
joint.core = joint._core                                   # eager, so the diagnostics are recorded
joint.diag = {}
c = step.coupler
label = "test" if ("test" in START or START == "true") else "control"
d0 = F.day_of("2005-02-01") if label == "test" else F.day_of("1990-05-01")
if START == "true":
    first, days = 0, torch.tensor([d0])
    data = F.Data([2004, 2005], grid, normalisation, device)
    memory = data.true_start(days, c.to_grid)
    l2, frazil, parts = data.ice_start(days, device); ice_prev, ice_cur = l2[:, :18], l2[:, 18:]
else:
    st = torch.load(F.RUN / START, map_location=device, weights_only=False)
    first = st["day"]
    memory, ice_prev, ice_cur, parts, frazil = (st[k] for k in ("memory", "ice_prev", "ice_cur", "parts", "frazil"))
    days = torch.tensor([d0 + first]) if label == "test" else torch.tensor([d0 + first % 365])
    yr = int(str(np.datetime64(f"{nat.FIRST_YEAR}-01-01") + np.timedelta64(int(days[0]), "D"))[:4])
    data = F.Data([yr - 1, yr, yr + 1], grid, normalisation, device)
loader = T.JointLoader(data, npl.GridTables(grid, device), device)
lat = torch.as_tensor(np.broadcast_to(grid.latitude[:, None], grid.mask.shape).ravel()[grid.ocean_cells].copy(), device=device)
area = c.cell_area.double()
bands = [("Arctic >66N", lat > 66), ("N 15-66", (lat > 15) & (lat <= 66)), ("tropics", lat.abs() <= 15),
         ("S 15-60", (lat < -15) & (lat >= -60)), ("Antarctic", lat < -60)]
anom = 0.0
loader.request(days)
with torch.no_grad():
    for day in range(DAYS):
        di = loader.get()
        if day + 1 < DAYS:
            loader.request(days + day + 1)
        blocks = memory.ring.unflatten(1, (2, nat.MEMORY_BLOCK_DAYS)).mean(2)
        for k in range(nat.STEPS_PER_DAY):
            inputs = npl.step_inputs(di, k)
            with torch.autocast("cuda", dtype=torch.float16):
                pred, ice_new, parts, _, frazil = joint(memory.last2, blocks, ice_prev, ice_cur, parts, frazil, inputs)
            memory = memory.advance(pred.float(), inputs["steps"], c)
            ice_prev, ice_cur = ice_cur, ice_new
        mean, std = c.normalisation.state(inputs["steps"])
        anom = anom + (c.at_ocean(memory.last2[:, -6:]).double()[0, 2:4] * std[0, 2:4])      # SST, SSS anomaly
d = joint.diag
per_day = nat.STEPS_PER_DAY / d["steps"]
print(f"start {START} (day {first}), {DAYS} days, weights epoch {s['epoch']}; K/day (SST) and psu/day (SSS), area means")
for v, name in ((0, "SST"), (1, "SSS")):
    for b, m in bands:
        w = lambda x: float((x[0, v][m] * area[m]).sum() / area[m].sum())
        terms = " ".join(f"{t} {w(d[t]) * per_day:+.4f}" for t in ("network", "flux", "tie", "clamps"))
        print(f"  {name} {b:12s} anomaly {float((anom[v][m] * area[m]).sum() / area[m].sum()) / DAYS:+.2f}: {terms}")
