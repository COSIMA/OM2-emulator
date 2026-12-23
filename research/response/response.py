"""Does the network's transport restore or amplify column anomalies, cell by cell? From ACCESS-OM2's state on one
date, a control and K members with smooth random anomalies (heat and salt column z, in last2 and the ring alike, as a
persistent anomaly); one day of steps. Per cell, the regression of the transport-convergence difference (member minus
control: the network's proposed transport, before the limiter, and after it) on the imposed anomaly a:
    lambda = sum_k dT_k a_k / sum_k a_k^2     (per day; < 0 restores, > 0 amplifies)
    python response.py NETWORK GPU_INDEX OUT_DIR"""
import sys
from pathlib import Path
import torch
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
from Experiment import native_pool as pool

NETWORK, I, OUT = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
K, AMP, SMOOTH = 16, 0.3, 4
rec = {}
_limit = nat.FaceTransport.limit
def limit(self, e, n, f, up, down):
    r = _limit(self, e, n, f, up, down)
    rec["raw"], rec["lim"] = self.converge(e, n, f), self.converge(*r[:3])
    return r
nat.FaceTransport.limit = limit

with torch.no_grad():
    rank, world, device = pool.setup()
    torch.manual_seed(1000 + I)
    grid, normalisation, c, step, _, _, _ = pool.build(device)
    step.network.load_state_dict(torch.load(NETWORK, map_location=device, weights_only=True)); step.eval()
    dissipation = nat.NativeDissipation(c.mask.cpu(), nat.DISSIPATION).to(device)
    data = pool.TrainData([1980, 1981], grid, normalisation, device)
    loader = pool.DayLoader(data, pool.GridTables(grid, device), device)
    day = nat.year_start_step(1981) // nat.STEPS_PER_DAY + 15 + 45 * I              # 8 dates through 1981
    B = K + 1
    memory = data.true_start(torch.full((B,), day), c.to_grid)
    mask = c.mask.to(torch.float64)
    def smooth_field():
        x = c.to_grid(torch.randn(1, 1, len(c.ocean_index), device=device, dtype=torch.float64))[0, 0]
        for _ in range(SMOOTH):
            s, n = x * mask, mask.clone()
            for sh, d in ((1, -1), (-1, -1), (1, -2), (-1, -2)):
                s = s + torch.roll(x * mask, sh, d); n = n + torch.roll(mask, sh, d)
            x = s / n.clamp(min=1) * mask
        z = c.at_ocean(x[None, None])[0, 0]
        return z / z.std()
    a = torch.zeros(B, 2, len(c.ocean_index), device=device, dtype=torch.float64)
    for b in range(1, B):
        for v in range(2):
            a[b, v] = AMP * smooth_field()
    ag = c.to_grid(a.float())
    memory.last2[:, 0:2] += ag; memory.last2[:, 6:8] += ag
    memory.ring[:, :, 0:2] += a.float()[:, None]
    loader.request(torch.full((B,), day))
    inputs_day = loader.get()
    first_std = None
    sums = {"raw": 0, "lim": 0}
    for k in range(nat.STEPS_PER_DAY):
        inputs = pool.step_inputs(inputs_day, k)
        if first_std is None:
            _, std = normalisation.state(inputs["steps"], -1)
            first_std = std[:, nat.COLUMNS].double()                                  # (B, 2, N) physical per z
        with torch.autocast("cuda", dtype=torch.float16):
            forcing, fluxes = c(memory.last2[:, -6:], inputs)
            pred = step(memory.prior(c.to_grid), forcing, inputs["steps"], fluxes, inputs["aice"])
        pred = dissipation(pred.float())
        memory = memory.advance(pred, inputs["steps"], c)
        for key in sums:
            T = c.at_ocean(rec[key])[:, :2] / c.cell_area.double()                      # (B, 2, N) per m2
            sums[key] = sums[key] + (T - T[:1])
    a_phys = a * first_std
    out = {"a2": (a_phys[1:] ** 2).sum(0).cpu()}
    for key in sums:
        out[f"dTa_{key}"] = (sums[key][1:] * a_phys[1:]).sum(0).cpu()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(out, OUT / f"gpu{I}.pt")
    print(f"gpu {I}: day {day} done", flush=True)
