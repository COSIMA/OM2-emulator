"""Native dissipation rate (CPU). (1) How a small white-noise perturbation of the state grows per step in the coupled
native step, with dissipation kappa per step (both the clean and the perturbed run damped), over 2 days from three
starts in 1981. (2) What kappa costs ACCESS-OM2's own daily means: rms of 16 dissipation steps on a day's state over
the rms of the true day-to-day change (surface variables)."""
import os, sys, time
os.environ["TORCH_COMPILE_DISABLE"] = "1"
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
import torch
from Experiment import native as nat
from Experiment import native_pool as pool
from Experiment.constraints import GridScaleDissipation
torch.Tensor.pin_memory = lambda self, *a, **k: self      # no GPU here
torch.set_num_threads(len(os.sched_getaffinity(0)))
dev = torch.device("cpu")
NETWORK = sys.argv[1]
BASE = 0.0013 / nat.STEPS_PER_DAY
KAPPAS = [0.0] + [BASE * m for m in (4, 16, 64, 128, 256)]
EPS, DAYS = 0.01, 2
grid, normalisation, c, step, _, _, _ = pool.build(dev)
step.network.load_state_dict(torch.load(NETWORK, map_location=dev, weights_only=True))
step.eval()
data = pool.TrainData([1980, 1981], grid, normalisation, dev)
tables = pool.GridTables(grid, dev)
S = nat.STEPS_PER_DAY
surf = torch.tensor(nat.SURFACE)
names = ["SST", "SSS", "u", "v"]

def day_inputs(days):
    out = data.day_host(days)
    steps = out["days"][:, None] * S + torch.arange(S)
    records = out["records"][:, :, torch.arange(S) // 2].permute(0, 2, 1, 3)
    return {"steps": steps, "records": records.float(), "rest": out["rest"], "aice": out["aice"].float(),
            "top_cell_mass": tables.top_mass(steps), "restoring_target": tables.restoring_target(steps)}

year0 = nat.year_start_step(1981) // S
nk = len(KAPPAS)
diss = [GridScaleDissipation(c.mask, k) for k in KAPPAS]
print("kappa per step:", [f"{k:.2e}" for k in KAPPAS], flush=True)
with torch.no_grad():
    for doy in (15, 105, 150):
        t0 = time.time()
        first = year0 + doy
        B = 2 * nk                                   # rows: kappa i clean (i), perturbed (nk + i)
        memory = data.true_start(torch.full((B,), first), c.to_grid)
        g = torch.Generator().manual_seed(0)
        noise = EPS * torch.randn(1, 6, len(c.ocean_index), generator=g)
        noise[:, nat.COLUMNS] = 0
        pert = torch.zeros(B, 12, len(c.ocean_index)); pert[nk:] = noise.repeat(1, 2, 1)
        memory.last2 = memory.last2 + c.to_grid(pert)
        def amp(m):
            d = c.at_ocean(m.last2[nk:, -6:] - m.last2[:nk, -6:])[:, surf]
            return d.pow(2).mean(-1).sqrt()          # (nk, 4)
        a0 = amp(memory)
        for dd in range(DAYS):
            inp = day_inputs(torch.full((B,), first + dd))
            for k in range(S):
                x = pool.step_inputs(inp, k)
                forcing, fluxes = c(memory.last2[:, -6:], x)
                pred = step(memory.prior(c.to_grid), forcing, x["steps"], fluxes[:, nat.COLUMN_FLUXES]).float()
                for i in range(nk):
                    for r in (i, nk + i):
                        pred[r, surf] = diss[i](pred[r:r + 1, surf])[0]
                memory = memory.advance(pred, x["steps"], c)
            g_step = (amp(memory) / a0) ** (1 / (S * (dd + 1)))
            print(f"day of year {doy} + {dd + 1} days ({time.time() - t0:.0f} s): per-step gain of the perturbation (SST SSS u v)", flush=True)
            for i in range(nk):
                print(f"   kappa {KAPPAS[i]:.2e}: " + " ".join(f"{v:.4f}" for v in g_step[i].tolist()), flush=True)
    # (2) cost on ACCESS-OM2's own daily means, 24 days through 1981
    days = year0 + torch.arange(5, 360, 15)
    z, z1 = data.day_z(days)[:, surf], data.day_z(days + 1)[:, surf]
    true = c.to_grid(z1 - z); zg = c.to_grid(z)
    rms = lambda t: c.at_ocean(t).pow(2).mean((0, 2)).sqrt()
    print("\ncost: rms(16 dissipation steps on ACCESS-OM2's day) / rms(its true day-to-day change), SST SSS u v")
    for i, k in enumerate(KAPPAS[1:], 1):
        y = zg.clone()
        for _ in range(S):
            y = diss[i](y)
        print(f"   kappa {k:.2e}: " + " ".join(f"{v:.3f}" for v in (rms(y - zg) / rms(true)).tolist()), flush=True)
