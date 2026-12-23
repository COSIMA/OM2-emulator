"""Where the joint step's time goes: one rank, batch 4, a 2-day window with grad on day 2; then torch.profiler on 4 steps."""
import os, time, sys
os.environ.setdefault("SMOKE", "1")
import torch
import train as T
from Experiment import native as nat, native_pool as npl

import os as _o
_o.environ["SLURM_NTASKS"] = "1"                     # each rank on its own: no process group
rank, world, device = npl.setup()
rank = int(_o.environ.get("SLURM_PROCID", 0))
print(f"rank {rank} threads {torch.get_num_threads()} affinity {len(_o.sched_getaffinity(0))}", flush=True)
grid, normalisation, coupler, _, losses, mask, area = npl.build(device)
network = nat.native_network(npl.WIDTH_MULTIPLIER); network.tendency_network.compile()
step = T.JointStep(network, coupler).to(device)
import numpy as np
lat = torch.from_numpy(np.broadcast_to(grid.latitude[:, None], grid.mask.shape).ravel()[grid.ocean_cells].copy()).float()
ice = T.icep.IceStep(grid.mask, torch.from_numpy(grid.ocean_cells).long(), torch.from_numpy(grid.area).float(), lat,
                     torch.load(T.ROOT / "ice" / "stats_1970.pt")).to(device)
ice.unet = ice.unet.to(memory_format=torch.channels_last)
joint = T.Joint(step, ice, grid, device).to(device)
data = T.JointData([1975], grid, normalisation, device)
loader = T.JointLoader(data, npl.GridTables(grid, device), device)
days = torch.tensor([nat.year_start_step(1975) // 16 + 100 + i for i in range(4)])
S = lambda: torch.cuda.synchronize()
def tm(f, n=3):
    f(); S(); t = time.time()
    for _ in range(n): f()
    S(); return (time.time() - t) / n
t = time.time(); loader.request(days); di = loader.get(); S(); print(f"loader day: {time.time()-t:.2f} s", flush=True)
t = time.time(); [data.day_host(days) for _ in range(3)]; print(f"day_host: {(time.time()-t)/3:.2f} s", flush=True)
memory = data.true_start(days, coupler.to_grid)
l2, fz, parts = data.ice_start(days, device)
prev, cur = l2[:, :18], l2[:, 18:]
blocks = memory.ring.unflatten(1, (2, nat.MEMORY_BLOCK_DAYS)).mean(2)
inputs = npl.step_inputs(di, 0)
args = (memory.last2, blocks, prev, cur, parts, fz, inputs)
with torch.no_grad():
    with torch.autocast("cuda", dtype=torch.float16):
        print(f"joint fwd no-grad: {tm(lambda: joint(*args)):.3f} s/step", flush=True)
        partner = torch.zeros(4, 7, cur.shape[-1], device=device)
        k = joint.step_in_year(inputs["steps"])
        with torch.autocast("cuda", enabled=False):
            print(f"ice fwd alone: {tm(lambda: ice(prev, cur, inputs['atm9'].float(), partner, k)):.3f} s/step", flush=True)
def fb():
    with torch.autocast("cuda", dtype=torch.float16):
        out = T.recompute_in_backward(joint, *args, use_reentrant=False)
    (out[0].float().pow(2).mean() + out[1].pow(2).mean()).backward()
print(f"joint fwd+bwd: {tm(fb):.3f} s/step", flush=True)
for rep in range(2):
    t = time.time(); T.window(joint, data, loader, days, 2, {1}, losses, mask, area, device)[0].backward(); S()
    print(f"rank {rank} 2-day window (1 grad day) rep {rep}: {time.time()-t:.1f} s", flush=True)
for rep in range(2):
    t = time.time()
    with torch.no_grad(): T.window(joint, data, loader, days, 2, set(), losses, mask, area, device); S()
    print(f"rank {rank} 2-day window no grad rep {rep}: {time.time()-t:.1f} s", flush=True)
t = time.time(); m = data.true_start(days, coupler.to_grid); S(); print(f"true_start {time.time()-t:.2f} s", flush=True)
t = time.time(); data.ice_start(days, device); S(); print(f"ice_start {time.time()-t:.2f} s", flush=True)
t = time.time()
for k in range(16): m = m.advance(memory.last2[:, -6:], di["steps"][:, k], coupler)
S(); print(f"advance x16 {time.time()-t:.2f} s", flush=True)
for rep in range(3):
    d2 = days + 37 * (rep + 1)
    t = time.time(); T.window(joint, data, loader, d2, 5, {1, 3}, losses, mask, area, device)[0].backward(); S()
    print(f"rank {rank} 5-day window new days rep {rep}: {time.time()-t:.1f} s", flush=True)
