"""Free-run speed: simulated days per second for B members on one GPU, eager or compiled.
    python bench.py B MODE DAYS     MODE: eager | net (torch.compile the network) | all (the step and coupler) |
                                          all-graphs (the same, mode="reduce-overhead": HIP graphs)"""
import sys, time
import torch
import os
sys.path.insert(0, os.environ.get("SRC", "/software/projects/pawsey0364/txs156/OM2-emulator/src"))
from Experiment import native as nat
from Experiment import native_pool as pool
from Experiment import native_freerun as fr

B, MODE, DAYS = int(sys.argv[1]), sys.argv[2].replace("-old", ""), int(sys.argv[3])
NETWORK = "/scratch/pawsey0364/txs156/OM2-emulator/native/growth_pilot/network.pt"
with torch.no_grad():
    rank, world, device = pool.setup()
    grid, normalisation, coupler, step, _, _, _ = pool.build(device)
    step.network.load_state_dict(torch.load(NETWORK, map_location=device, weights_only=True))
    step.eval()
    c = coupler
    dissipation = nat.NativeDissipation(c.mask.cpu(), nat.DISSIPATION).to(device)
    if MODE == "net":
        step.network = torch.compile(step.network)
    elif MODE.startswith("all"):
        kw = {"mode": "reduce-overhead"} if MODE == "all-graphs" else {}
        step_f, coupler_f, diss_f = torch.compile(step, **kw), torch.compile(c, **kw), torch.compile(dissipation, **kw)
    if not MODE.startswith("all"):
        step_f, coupler_f, diss_f = step, c, dissipation
    first, last = fr.year_days(1981, 1981)
    data = pool.TrainData([1980, 1981], grid, normalisation, device)
    loader = pool.DayLoader(data, pool.GridTables(grid, device), device)
    memory = data.true_start(torch.full((B,), first), c.to_grid)
    loader.request(torch.full((B,), first))
    t = []
    for i, day in enumerate(range(first, first + DAYS)):
        t0 = time.time()
        day_inputs = loader.get()
        loader.request(torch.full((B,), day + 1))
        for k in range(nat.STEPS_PER_DAY):
            inputs = pool.step_inputs(day_inputs, k)
            if MODE == "all-graphs":
                torch.compiler.cudagraph_mark_step_begin()
            with torch.autocast("cuda", dtype=torch.float16):
                forcing, fluxes = coupler_f(memory.last2[:, -6:], inputs)
                if MODE == "all-graphs":
                    forcing, fluxes = forcing.clone(), fluxes.clone()
                pred = step_f(memory.prior(c.to_grid), forcing, inputs["steps"], fluxes, inputs["aice"])
                if MODE == "all-graphs":
                    pred = pred.clone()
            pred = diss_f(pred.float())
            if MODE == "all-graphs":
                pred = pred.clone()
            memory = memory.advance(pred, inputs["steps"], c)
        torch.cuda.synchronize()
        t.append(time.time() - t0)
    if len(sys.argv) > 4:                 # profile one more day
        from torch.profiler import profile, ProfilerActivity
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            day_inputs = loader.get()
            for k in range(nat.STEPS_PER_DAY):
                inputs = pool.step_inputs(day_inputs, k)
                with torch.autocast("cuda", dtype=torch.float16):
                    forcing, fluxes = coupler_f(memory.last2[:, -6:], inputs)
                    pred = step_f(memory.prior(c.to_grid), forcing, inputs["steps"], fluxes, inputs["aice"])
                pred = diss_f(pred.float())
                memory = memory.advance(pred, inputs["steps"], c)
            torch.cuda.synchronize()
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=25), flush=True)
        print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=15), flush=True)
        ev = prof.key_averages()
        print("kernels launched per step:", sum(e.count for e in ev if e.device_type.name == "CUDA") / nat.STEPS_PER_DAY, flush=True)
    warm = t[DAYS // 3:]
    z = c.at_ocean(memory.last2).abs().amax().item()
    print(f"B={B} {MODE:10s}: first day {t[0]:.1f} s; then {sum(warm) / len(warm):.3f} s/day "
          f"({sum(warm) / len(warm) / B:.3f} s per member-day); 10 years ~{sum(warm) / len(warm) * 3652 / 60:.0f} min; max|z| {z:.1f} checksum {c.at_ocean(memory.last2).double().sum().item():.10e}", flush=True)
