"""Smoke test of the face-transport step (NativeStep with FaceTransport) on gpu-dev:
1. FaceTransport on random outputs: the ocean total of the convergence is 0 (to float64 rounding), land untouched.
2. The step on ACCESS-OM2's own 1981 state with pilot 2's 900-update network warm-started (its surface outputs kept,
   the four transport outputs zero) and with random transport outputs: the ocean heat and salt change by exactly
   5400 x the coupled flux.
3. Gradients reach the transport outputs; forward + backward time of one batch-step.
Saves the warm-started network (the seed of the face-transport pilot)."""
import sys, time, torch, numpy as np
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
from Experiment import native_pool as pool
dev = torch.device("cuda", 0)
grid, normalisation, coupler, step, _, _, _ = pool.build(dev)
c = coupler
A = torch.from_numpy(grid.area).double().to(dev)

# 1. conservation of FaceTransport alone
B = 4
east, north = torch.randn(2, B, 2, *c.mask.shape, device=dev)
scale = torch.rand(B, 2, *c.mask.shape, device=dev, dtype=torch.float64) * c.mask.double() * 1e18
conv = step.faces(east, north, scale)
total = (conv * c.mask.double()).sum((-1, -2)); size = conv.abs().sum((-1, -2))
print("1. ocean total / sum |convergence|:", (total / size).abs().max().item(), "| on land:", (conv * (1 - c.mask.double())).abs().max().item(), flush=True)

# 2. warm start from the 900-update network
old = torch.load("/scratch/pawsey0364/txs156/OM2-emulator/native/pilot2_run/networks/updates00900.pt", map_location=dev, weights_only=True)
new = step.network.state_dict()
for k, v in old.items():
    if new[k].shape == v.shape:
        new[k] = v
    else:                                              # the last layer: 6 -> 8 outputs
        new[k] = torch.zeros_like(new[k]); new[k][nat.SURFACE] = v[nat.SURFACE]
        print("   warm start, surface outputs only:", k, tuple(v.shape), "->", tuple(new[k].shape))
step.network.load_state_dict(new)
out_dir = nat.NATIVE_CACHE / "face_seed"; out_dir.mkdir(exist_ok=True)
torch.save(step.network.state_dict(), out_dir / "network_from_pilot2_u00900.pt")

data = pool.TrainData([1980, 1981], grid, normalisation, dev)
loader = pool.DayLoader(data, pool.GridTables(grid, dev), dev)
yf = torch.load(nat.NATIVE_CACHE / "year_1981.pt", weights_only=False, mmap=True)
y0 = nat.year_start_step(1981)
days = y0 // nat.STEPS_PER_DAY + torch.tensor([80, 150, 220, 300])
loader.request(days); day_inputs = loader.get()
ring = torch.stack([data.day_z(int(d) - nat.MEMORY_DAYS + torch.arange(nat.MEMORY_DAYS)) for d in days.tolist()])
blocks = ring.unflatten(1, (2, nat.MEMORY_BLOCK_DAYS)).mean(2)
k = 5
inputs = pool.step_inputs(day_inputs, k)
g = days * nat.STEPS_PER_DAY + k
idx = (g - y0).tolist()
x = torch.stack([yf["state"][[i - 2, i - 1]] for i in idx]).to(dev).double()
mean, std = normalisation.state(torch.stack([g - 2, g - 1]).T.flatten().to(dev))
last2 = c.to_grid(((x.flatten(0, 1) - mean) / std).float().view(len(days), 12, -1))
prior = torch.cat([c.to_grid(blocks[:, 0]), c.to_grid(blocks[:, 1]), last2], dim=1)
forward = step.network.forward
for label, noise in (("warm start (transport outputs 0)", 0.0), ("random transport outputs", 1.0)):
    def perturbed(*a, noise=noise):
        o = forward(*a); o = o.clone()
        o[:, nat.COLUMNS + nat.FACES] += noise * torch.randn_like(o[:, nat.COLUMNS + nat.FACES])
        return o
    step.network.forward = perturbed
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        forcing, fluxes = c(last2[:, -6:], inputs)
        out = step(prior, forcing, g.to(dev), fluxes[:, nat.COLUMN_FLUXES])
    m1, s1 = (q[:, nat.COLUMNS].double() for q in normalisation.state(g.to(dev)))
    X1 = c.at_ocean(out[:, nat.COLUMNS]).double() * s1 + m1
    X0 = x[:, 1][:, nat.COLUMNS]
    budget = ((X1 - X0 - nat.STEP_SECONDS * fluxes[:, nat.COLUMN_FLUXES].double()) * A).sum(-1)
    flux_total = ((nat.STEP_SECONDS * fluxes[:, nat.COLUMN_FLUXES].double()).abs() * A).sum(-1)
    T = ((X1 - X0 - nat.STEP_SECONDS * fluxes[:, nat.COLUMN_FLUXES].double()).abs() * A).sum(-1)
    print(f"2. {label}: ocean change - 5400 x flux, relative to sum|flux| (heat, salt):",
          (budget / flux_total).abs().amax(0).tolist(), "| to sum|transport|:", (budget / T).abs().amax(0).tolist(),
          "| finite:", bool(torch.isfinite(out).all()), flush=True)
step.network.forward = forward

# 3. gradients and timing
step.train()
torch.cuda.synchronize(); times = []
for r in range(4):
    t = time.time()
    with torch.autocast("cuda", dtype=torch.float16):
        forcing, fluxes = c(last2[:, -6:], inputs)
        out = step(prior, forcing, g.to(dev), fluxes[:, nat.COLUMN_FLUXES])
        loss = (out[:, nat.COLUMNS].float() ** 2).mean()
    step.network.zero_grad(); loss.backward(); torch.cuda.synchronize(); times.append(time.time() - t)
w = step.network.tendency_network.dec3.conv.weight.grad
print("3. |grad| of the last layer by output (east heat, east salt, SST, SSS, u, v, north heat, north salt):",
      [f"{x:.2e}" for x in w.abs().flatten(1).sum(1).tolist()], flush=True)
print(f"   forward + backward, batch {len(days)}: {np.median(times[1:]) * 1000:.0f} ms", flush=True)
