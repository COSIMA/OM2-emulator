"""fast.FastJoint against train.Joint: the same step (first step from ACCESS-OM2's state: the ocean's output does not
depend on the ice network's, so it must agree to rounding; the ice's new state differs by the ice network's float16),
gradients of a 1-day window, and the time of a day without and with gradient, batch 4 x 2 members."""
import os, sys, time
os.environ.setdefault("MODE", "eval")
sys.path.insert(0, "/scratch/pawsey0364/txs156/OM2-emulator/research/joint")
import torch
import full as F, train as T, fast
from train import nat, npl

device = torch.device("cuda", 0)
torch.cuda.set_device(device)
grid, normalisation, step, ice, joint, losses, mask, area = F.build(device)
t = time.time()
fj, joint = joint, joint.inner           # build gives the fused step (FastJoint) around train.Joint
print(f"FastJoint built in {time.time() - t:.0f} s; stress gather K = {fj.stress_idx.shape[1]}", flush=True)
S = torch.cuda.synchronize
B = F.BATCH_PER_GPU * T.MEMBERS
days = torch.tensor([F.day_of("1990-04-01") + 37 * i for i in range(F.BATCH_PER_GPU)]).repeat_interleave(T.MEMBERS)
data = F.Data([1990], grid, normalisation, device)
loader = T.JointLoader(data, npl.GridTables(grid, device), device)
# random (not zero) output layers, so the networks' outputs matter
torch.manual_seed(1)
for net in (step.network.tendency_network.unet, ice.unet.unet):
    torch.nn.init.normal_(net.dec3.conv.weight, std=0.02)

def run(j, n_days, grad_days):
    loss, _ = T.window(j, data, loader, days, n_days, grad_days, losses, mask, area, device, T.MEMBERS)
    if torch.is_tensor(loss) and loss.requires_grad:
        loss.backward()


run(fj, 1, set()); S()
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    run(fj, 1, set()); S()
print(prof.key_averages().table(sort_by="self_device_time_total", row_limit=30, max_name_column_width=90))
