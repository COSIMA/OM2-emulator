"""Stability probe: which perturbations of the emulator's state grow, and how fast, without waiting for them to drift.

Bred vectors (block power iteration on the free run's own nonlinear map). On each GPU, member 0 is the control (a free
run from ACCESS-OM2's state, as native_freerun), member 1 a null twin (no perturbation: the fp16 noise floor) and
members 2..B-1 carry perturbations of the whole memory (last2 and the 60-day ring). Every CYCLE_DAYS days the
perturbations (member - control) are Gram-Schmidt orthonormalised in the z-norm of last2 at ocean cells and rescaled
to EPS: the R diagonal is each mode's growth over the cycle. Converges to the fastest-growing directions along the
trajectory, wherever they are. Each GPU is an independent subspace (its own seed): agreement between GPUs is a check.

    srun ... python -u probe.py NETWORK OUT FIRST_YEAR LAST_YEAR
"""
import sys
import time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
from Experiment import native_pool as pool
from Experiment.native_freerun import year_days

B = 9                    # control, null twin, 7 modes
CYCLE_DAYS = 30
EPS = 10.0               # L2 norm (z) of each perturbation over last2's 12 x N ocean values (rms ~0.011 z if spread)
VARS = ["heat", "salt", "SST", "SSS", "u", "v"]


@torch.no_grad()
def main(network_path, out, first_year, last_year):
    rank, world, device = pool.setup()
    torch.manual_seed(777 + rank)
    grid, normalisation, coupler, step, _, _, _ = pool.build(device)
    step.network.load_state_dict(torch.load(network_path, map_location=device, weights_only=True))
    step.eval()
    c = coupler
    import xarray as xr
    with xr.open_dataset(pool.GRID_PATH) as g:
        lat = g["geolat_t"].values.ravel()[grid.ocean_cells]
        lon = g["geolon_t"].values.ravel()[grid.ocean_cells]
    weddell = torch.from_numpy((lat < -70) & (lon > -70) & (lon < -30)).to(device)
    dissipation = nat.NativeDissipation(c.mask.cpu(), nat.DISSIPATION).to(device)
    first, last = year_days(first_year, last_year)
    data = pool.TrainData(list(range(first_year - 1, last_year + 1)), grid, normalisation, device)
    loader = pool.DayLoader(data, pool.GridTables(grid, device), device)
    N = len(c.ocean_index)
    memory = data.true_start(torch.full((B,), first), c.to_grid)
    M = B - 2
    x = torch.randn(M, 6, N, device=device, dtype=torch.float64).repeat(1, 2, 1)      # same noise in both steps
    x = x * (EPS / x.flatten(1).norm(dim=1))[:, None, None]
    memory.last2 = memory.last2.clone()
    memory.last2[2:] = memory.last2[2:] + c.to_grid(x.float())
    history, noise_floor, modes = [], [], None
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    loader.request(torch.full((B,), first))
    for i, day in enumerate(range(first, last)):
        day_inputs = loader.get()
        if day + 1 < last:
            loader.request(torch.full((B,), day + 1))
        for k in range(nat.STEPS_PER_DAY):
            inputs = pool.step_inputs(day_inputs, k)
            with torch.autocast("cuda", dtype=torch.float16):
                forcing, fluxes = c(memory.last2[:, -6:], inputs)
                pred = step(memory.prior(c.to_grid), forcing, inputs["steps"], fluxes, inputs["aice"])
            memory = memory.advance(dissipation(pred.float()), inputs["steps"], c)
        if (i + 1) % CYCLE_DAYS:
            continue
        assert memory.phase == 0
        # perturbations of the whole memory, relative to the control
        d_last2 = memory.last2[1:].double() - memory.last2[:1].double()          # (B-1, 12, H, W)
        d_ring = memory.ring[1:].double() - memory.ring[:1].double()             # (B-1, 60, 6, N)
        xs = c.at_ocean(d_last2)                                                 # (B-1, 12, N)
        noise_floor.append(float(xs[0].norm()))
        d_last2, d_ring, xs = d_last2[1:], d_ring[1:], xs[1:]
        bad = ~torch.isfinite(xs.flatten(1)).all(1)
        if bad.any():
            print(f"rank {rank} cycle {len(history)}: {int(bad.sum())} modes non-finite, reseeded", flush=True)
            fresh = torch.randn_like(xs[bad])
            xs[bad], d_last2[bad], d_ring[bad] = fresh, c.to_grid(fresh.float()).double(), 0.0
        growth = torch.empty(M, dtype=torch.float64)
        for j in range(M):                                                       # modified Gram-Schmidt
            for q in range(j):
                coef = (xs[j] * xs[q]).sum()
                xs[j] -= coef * xs[q]; d_last2[j] -= coef * d_last2[q]; d_ring[j] -= coef * d_ring[q]
            r = xs[j].norm()
            growth[j] = r / EPS
            xs[j] /= r; d_last2[j] /= r; d_ring[j] /= r
        history.append(growth)
        modes = xs.float()                                                       # unit vectors (M, 12, N)
        last2, ring = memory.last2.clone(), memory.ring.clone()
        last2[1] = last2[0]; ring[1] = ring[0]                                   # null twin back onto the control
        last2[2:] = (last2[:1].double() + EPS * d_last2).to(last2.dtype)
        ring[2:] = (ring[:1].double() + EPS * d_ring).to(ring.dtype)
        memory = nat.NativeMemory(last2, ring, memory.day_sum, memory.phase)
        if rank == 0:
            g = ", ".join(f"{v:.2f}" for v in growth.tolist())
            print(f"cycle {len(history):2d} (day {i + 1}, {time.time() - t0:.0f} s): growth per {CYCLE_DAYS} d [{g}]  null twin {noise_floor[-1]:.3g}", flush=True)
    # describe the final modes
    lines = []
    for j in range(M):
        e = modes[j, 6:].double() ** 2 + modes[j, :6].double() ** 2              # (6, N) energy over both steps
        total = e.sum()
        var_share = (e.sum(1) / total).tolist()
        cell_e = e.sum(0)
        top = torch.argsort(-cell_e)[:100]
        top100 = float(cell_e[top].sum() / total)
        wed = float(cell_e[weddell].sum() / total)
        g = torch.stack([h[j] for h in history[-6:]]).double()
        rate = float(g.log().mean())                                              # per cycle, last 6 cycles
        efold = CYCLE_DAYS / rate if rate > 0 else float("inf")
        k = int(top[0])
        lines.append((rate, f"rank {rank} mode {j}: growth/cycle {np.exp(rate):.3f} (e-fold {efold:.0f} d); top100 cells {top100:.0%}; "
                            f"Weddell {wed:.0%}; peak {lat[k]:.1f},{lon[k]:.1f}; vars " + " ".join(f"{v}{s:.0%}" for v, s in zip(VARS, var_share))))
    torch.save({"growth": torch.stack(history), "noise_floor": noise_floor, "modes": modes.half().cpu(), "lat": lat, "lon": lon,
                "eps": EPS, "cycle_days": CYCLE_DAYS, "network": str(network_path)}, out / f"modes_rank{rank}.pt")
    gathered = [None] * world
    torch.distributed.all_gather_object(gathered, lines) if world > 1 else gathered.__setitem__(0, lines)
    if rank == 0:
        allm = sorted([l for g in gathered for l in g], key=lambda t: -t[0])
        print(f"\nall modes, fastest first (growth over the last 6 cycles):", flush=True)
        for _, l in allm:
            print(l, flush=True)
        print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)
    if world > 1:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
