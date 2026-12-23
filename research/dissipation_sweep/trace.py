"""One undamped free run of a network from 1 January 1981 (CPU), to day 170 in chunks (NETWORK FIRST_DAY LAST_DAY, the state carried in trace_state.pt): every day, the largest |z| of each of the
6 variables at the end of the day, where it is (lat, lon), and the step it first passed 50 and 500."""
import os, sys, time
os.environ["TORCH_COMPILE_DISABLE"] = "1"
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
import numpy as np, torch
from Experiment import native as nat
from Experiment import native_pool as pool
torch.Tensor.pin_memory = lambda self, *a, **k: self      # no GPU here
torch.set_num_threads(len(os.sched_getaffinity(0)))
dev = torch.device("cpu")
grid, normalisation, c, step, _, _, _ = pool.build(dev)
step.network.load_state_dict(torch.load(sys.argv[1], map_location=dev, weights_only=True)); step.eval()
data = pool.TrainData([1980, 1981], grid, normalisation, dev); tables = pool.GridTables(grid, dev)
S = nat.STEPS_PER_DAY
H, W = grid.mask.shape; cells = np.asarray(grid.ocean_cells)
lat = np.repeat(grid.latitude, W)[cells]; lon = (np.tile(grid.longitude, H)[cells] + 180) % 360 - 180
names = ["heat", "salt", "SST", "SSS", "u", "v"]
def day_inputs(days):
    out = data.day_host(days); steps = out["days"][:, None] * S + torch.arange(S)
    records = out["records"][:, :, torch.arange(S) // 2].permute(0, 2, 1, 3)
    return {"steps": steps, "records": records.float(), "rest": out["rest"], "aice": out["aice"].float(),
            "top_cell_mass": tables.top_mass(steps), "restoring_target": tables.restoring_target(steps)}
first = nat.year_start_step(1981) // S
CKPT, D0, D1 = "/scratch/pawsey0364/txs156/OM2-emulator/research/dissipation_sweep/trace_state.pt", int(sys.argv[2]), int(sys.argv[3])
if D0 == 0:
    memory, passed = data.true_start(torch.tensor([first]), c.to_grid), {}
else:
    ck = torch.load(CKPT, weights_only=False)
    memory, passed = nat.NativeMemory(ck["last2"], ck["ring"], ck["day_sum"], ck["phase"]), ck["passed"]
t0 = time.time()
with torch.no_grad():
    for d in range(D0, D1):
        inp = day_inputs(torch.tensor([first + d]))
        for k in range(S):
            x = pool.step_inputs(inp, k)
            forcing, fluxes = c(memory.last2[:, -6:], x)
            pred = step(memory.prior(c.to_grid), forcing, x["steps"], fluxes[:, nat.COLUMN_FLUXES]).float()
            memory = memory.advance(pred, x["steps"], c)
            z = c.at_ocean(memory.last2[:, -6:])[0].abs()
            for lim in (20, 50, 500):
                if lim not in passed and (z > lim).any():
                    v, i = divmod(int(torch.nan_to_num(z, 1e9).flatten().argmax()), z.shape[1])
                    passed[lim] = (d, k); print(f"  first |z| > {lim}: day {d} step {k}, {names[v]} at {lat[i]:.1f},{lon[i]:.1f}", flush=True)
        z = c.at_ocean(memory.last2[:, -6:])[0]
        if d % 5 == 4 or d >= 140:
            zz = torch.nan_to_num(z.abs(), 1e9); i = zz.argmax(-1)
            print(f"day {d} ({time.time() - t0:.0f} s): " + "  ".join(f"{names[v]} {zz[v, i[v]]:.1f}@{lat[i[v]]:.0f},{lon[i[v]]:.0f}" for v in range(6)), flush=True)
        if not torch.isfinite(z).all():
            print("non-finite: stop"); break
torch.save({"last2": memory.last2, "ring": memory.ring, "day_sum": memory.day_sum, "phase": memory.phase, "passed": passed}, CKPT)
print(f"saved state after day {d}", flush=True)
