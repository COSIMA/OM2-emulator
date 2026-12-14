"""(1) UNet.block (one padding per 3-layer block) against padding every layer, float64, random weights and inputs, the
real mask; (2) fast.window with the normalisation carried from step to step against train.window on the same FastJoint
(every step computing its own), 2 days without gradient, the same noise; (3) the time of a day without and with
gradient through fast.window (as training: no recompute, backward at the day's end)."""
import os, sys, time
os.environ.setdefault("MODE", "eval")
sys.path.insert(0, "/scratch/pawsey0364/txs156/OM2-emulator/research/joint")
import torch
import full as F, train as T, fast
from train import nat, npl
from Emulator.om2_model_utils import fold_gate

device = torch.device("cuda", 0)
torch.cuda.set_device(device)
grid, normalisation, step, ice, joint, losses, mask, area = F.build(device)
S = torch.cuda.synchronize

# ---- (1)
gmask = torch.as_tensor(grid.mask, dtype=torch.float64, device=device)[None, None]
for name, unet in (("ocean", T.ocean_unet()), ("ice", T.ice_unet())):
    unet = unet.to(device).double()
    torch.manual_seed(0)
    torch.nn.init.normal_(unet.dec3.conv.weight, std=0.1)
    x = torch.randn(2, unet.enc1.conv.in_channels, *gmask.shape[-2:], device=device, dtype=torch.float64)

    def per_layer(layers, x, m):
        for layer in layers:
            x, m = layer(x, m)
            x = fold_gate(x)
        return x, m
    with torch.no_grad():
        new = unet(x, gmask)
        block = unet.block
        unet.block = per_layer
        old = unet(x, gmask)
        unet.block = block
    print(f"(1) {name} UNet: max |one padding per block - per layer| / max = "
          f"{float((new - old).abs().max() / old.abs().max()):.2e}", flush=True)

# ---- (2)
B = 4 * T.MEMBERS
days = torch.tensor([F.day_of("1990-04-01") + 37 * i for i in range(4)]).repeat_interleave(T.MEMBERS)
data = F.Data([1990], grid, normalisation, device)
loader = T.JointLoader(data, npl.GridTables(grid, device), device)
torch.manual_seed(1)
for net in (step.network.tendency_network.unet, ice.unet.unet):
    torch.nn.init.normal_(net.dec3.conv.weight, std=0.02)
with torch.no_grad():
    torch.manual_seed(5)
    _, e_carry = fast.window(joint, data, loader, days, 2, set(), losses, mask, area, device, T.MEMBERS)
    torch.manual_seed(5)
    _, e_own = T.window(joint, data, loader, days, 2, set(), losses, mask, area, device, T.MEMBERS)
print(f"(2) daily losses, carried / own normalisation:\n{torch.stack([e_carry, e_own], -1)}", flush=True)


# ---- (3)
def run(n_days, grad_days):
    for p in list(step.network.parameters()) + list(ice.unet.parameters()):
        p.grad = None
    fast.window(joint, data, loader, days, n_days, grad_days, losses, mask, area, device, T.MEMBERS,
                backward=lambda l: (l * 65536.0).backward(), recompute=False)


run(1, {0}); run(1, set())
S(); t = time.time(); run(2, set()); S(); t0 = (time.time() - t) / 2
S(); t = time.time(); run(2, {0, 1}); S(); t1 = (time.time() - t) / 2
print(f"(3) a day without gradient {t0:.2f} s, with {t1:.2f} s; an update (30 + 10 days) ~{30 * t0 + 10 * t1:.0f} s "
      f"(before these two changes: 0.65, 1.72, ~37)", flush=True)
