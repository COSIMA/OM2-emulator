"""Where a training update's GPU time goes, by part of the coupled step: one GCD, the training batch (4 x 2 members),
a 3-day window (days 0-1 without gradient, day 2 with). Each part's forward is timed with a synchronise either side
(no-gradient days: the forward alone), the gradient day as a whole (forward, recompute and backward); then
torch.profiler counts each part's kernels on one no-gradient day."""
import os, sys, time, collections
os.environ.setdefault("MODE", "eval")
sys.path.insert(0, "/scratch/pawsey0364/txs156/OM2-emulator/research/joint")
import torch
import full as F, train as T
from train import nat, npl

device = torch.device("cuda", 0)
torch.cuda.set_device(device)
grid, normalisation, step, ice, joint, losses, mask, area = F.build(device)
c = step.coupler
S = torch.cuda.synchronize
spent, calls, stack = collections.defaultdict(float), collections.Counter(), []
TIMING = [True]


def timed(name, module):
    """module.forward timed (exclusive of the timed parts inside it) and wrapped in a profiler range"""
    f = module.forward

    def wrapper(*a, **k):
        if not TIMING[0]:
            with torch.profiler.record_function(name):
                return f(*a, **k)
        S(); t = time.perf_counter(); stack.append(0.0)
        out = f(*a, **k)
        S(); dt = time.perf_counter() - t
        inner = stack.pop()
        spent[name] += dt - inner; calls[name] += 1
        if stack:
            stack[-1] += dt
        return out
    module.forward = wrapper


class Around(torch.nn.Module):
    """a compiled module held from outside, so the timer stays out of what torch.compile traces"""
    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, *a, **k):
        return self.inner(*a, **k)


step.network.tendency_network = Around(step.network.tendency_network)
ice.unet = Around(ice.unet)
timed("ocean UNet", step.network.tendency_network)
timed("ocean step (limiter, surface, columns)", step)
timed("ice UNet", ice.unet)
timed("ice step (faces, thermo, fluxes)", ice)
timed("joint: coupler, bulk, stress", joint)
B = 4 * T.MEMBERS
days = torch.tensor([F.day_of("1990-04-01") + 37 * i for i in range(4)]).repeat_interleave(T.MEMBERS)
data = F.Data([1990], grid, normalisation, device)
loader = T.JointLoader(data, npl.GridTables(grid, device), device)


def run(n_days, grad_days):
    loss, _ = T.window(joint, data, loader, days, n_days, grad_days, losses, mask, area, device, T.MEMBERS)
    if torch.is_tensor(loss) and loss.requires_grad:
        loss.backward()


run(2, {1})                                   # compile, warm up
for d in (spent, calls):
    d.clear()
S(); t = time.perf_counter(); run(2, set()); S(); t_nograd = (time.perf_counter() - t) / 2
parts = dict(spent)
TIMING[0] = False
S(); t = time.perf_counter(); run(1, set()); S(); t_nograd_free = time.perf_counter() - t
S(); t = time.perf_counter(); run(1, {0}); S(); t_grad = time.perf_counter() - t
print(f"\na day of 16 steps, batch {B}: no gradient {t_nograd_free:.2f} s (untimed), with gradient {t_grad:.2f} s")
print(f"an update (40 days, 10 with gradient), estimated: {30 * t_nograd_free + 10 * t_grad:.0f} s")
total = sum(parts.values())
print(f"\nforward of a no-gradient day by part (timed run, {t_nograd:.2f} s a day with the synchronises):")
for k, v in sorted(parts.items(), key=lambda kv: -kv[1]):
    print(f"  {k:42s} {v / 2:6.2f} s  {100 * v / total:5.1f}%")
print(f"  {'outside the joint step (memory, loss, data)':42s} {t_nograd - total / 2:6.2f} s")

from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    run(1, set()); S()
events = prof.events()
kernels = [e for e in events if e.device_type.name in ("CUDA", "PrivateUse1") or "kd" in e.name]
print(f"\nkernels on one no-gradient day: {len(kernels)}  ({len(kernels) / 16:.0f} a step)")
ranges = [e for e in events if e.name in ("ocean UNet", "ocean step (limiter, surface, columns)", "ice UNet",
                                          "ice step (faces, thermo, fluxes)", "joint: coupler, bulk, stress")]
by = collections.Counter()
for r in ranges:
    by[r.name] += 1
print("ranges seen:", dict(by))
print(prof.key_averages().table(sort_by="self_device_time_total", row_limit=25, max_name_column_width=60))
