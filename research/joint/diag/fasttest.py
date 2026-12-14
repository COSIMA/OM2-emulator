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
B = 4 * T.MEMBERS
days = torch.tensor([F.day_of("1990-04-01") + 37 * i for i in range(4)]).repeat_interleave(T.MEMBERS)
data = F.Data([1990], grid, normalisation, device)
loader = T.JointLoader(data, npl.GridTables(grid, device), device)
# random (not zero) output layers, so the networks' outputs matter
torch.manual_seed(1)
for net in (step.network.tendency_network.unet, ice.unet.unet):
    torch.nn.init.normal_(net.dec3.conv.weight, std=0.02)

# ---- one step, both ways, the same noise
c = step.coupler
memory = data.true_start(days, c.to_grid)
l2, frazil, parts = data.ice_start(days, device)
loader.request(days)
di = loader.get()
blocks = memory.ring.unflatten(1, (2, nat.MEMORY_BLOCK_DAYS)).mean(2)
args = (memory.last2, blocks, l2[:, :18], l2[:, 18:], parts, frazil, npl.step_inputs(di, 0))
outs = {}
for name, f in (("old", joint), ("fast", fj)):
    torch.manual_seed(7)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        outs[name] = [x.float() for x in f(*args)]
    S()
labels = ["ocean z", "ice state", "ice fluxes", "split", "frazil"]
for k, lab in enumerate(labels):
    a, b = outs["old"][k], outs["fast"][k]
    rel = float((a - b).abs().max() / a.abs().max().clamp_min(1e-30))
    print(f"step 1 {lab:10s}: max |fast - old| / max |old| = {rel:.2e}   finite {bool(torch.isfinite(b).all())}")


# ---- gradients of a 1-day window (with gradient), same seed
def grads(j):
    torch.manual_seed(11)
    for p in list(step.network.parameters()) + list(ice.unet.parameters()):
        p.grad = None
    loss, _ = T.window(j, data, loader, days, 1, {0}, losses, mask, area, device, T.MEMBERS)
    (loss * 65536.0).backward()             # as training's GradScaler: float16 gradients would underflow
    g_o = torch.cat([p.grad.flatten() for p in step.network.parameters() if p.grad is not None])
    g_i = torch.cat([p.grad.flatten() for p in ice.unet.parameters() if p.grad is not None])
    return float(loss), g_o, g_i


lo, go_o, go_i = grads(joint)
lf, gf_o, gf_i = grads(fj)
cos = lambda a, b: float((a * b).sum() / (a.norm() * b.norm()))
print(f"1-day loss old {lo:.5f} fast {lf:.5f}; gradient cosine ocean {cos(go_o, gf_o):.4f} "
      f"(norm ratio {float(gf_o.norm() / go_o.norm()):.3f}), ice {cos(go_i, gf_i):.4f} "
      f"(norm ratio {float(gf_i.norm() / go_i.norm()):.3f})", flush=True)


# ---- timing
def run(j, n_days, grad_days):
    loss, _ = T.window(j, data, loader, days, n_days, grad_days, losses, mask, area, device, T.MEMBERS)
    if torch.is_tensor(loss) and loss.requires_grad:
        loss.backward()


for name, j in (("old", joint), ("fast", fj)):
    run(j, 1, {0}); run(j, 1, set())                        # warm
    S(); t = time.time(); run(j, 2, set()); S(); t0 = (time.time() - t) / 2
    S(); t = time.time(); run(j, 2, {0, 1}); S(); t1 = (time.time() - t) / 2
    print(f"{name}: a day without gradient {t0:.2f} s, with {t1:.2f} s; an update (30 + 10 days) ~{30 * t0 + 10 * t1:.0f} s",
          flush=True)
print(f"GPU memory peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")

# ---- a gradient day without the recompute (the graph of the day's 16 steps kept), its backward at the day's end
T.recompute_in_backward = lambda f, *a, **k: f(*a)
torch.cuda.reset_peak_memory_stats()
run(fj, 1, {0}); S()
S(); t = time.time(); run(fj, 1, {0}); S(); t2 = time.time() - t
print(f"fast, no recompute: a day with gradient {t2:.2f} s, GPU memory peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
