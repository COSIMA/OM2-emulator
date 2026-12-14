"""Check of the fold constraint (Emulator.PartialConv2d, fold_gate): randomly initialised ocean and ice UNets (output
layers random too), random inputs, run on the real grid with its fold padding and on the top 100 rows 'unfolded' (the
same rows mirrored across the fold above them, vectors negated), as diag/rotation.py. The two must agree to rounding
on the fold rows."""
import os, sys, torch
os.environ.setdefault("MODE", "eval")
sys.path.insert(0, "/scratch/pawsey0364/txs156/OM2-emulator/research/joint")
import train as T
from train import nat, npl, icep
torch.manual_seed(0)
device = torch.device("cuda", 0)
grid = npl.build(device)[0]
mask = torch.as_tensor(grid.mask, dtype=torch.float32, device=device)[None, None]
H, W = mask.shape[-2:]
print("ocean mask symmetric across the fold (top row i <-> W-1-i):",
      bool((mask[0, 0, -1] == torch.flip(mask[0, 0, -1], (0,))).all()))
J0 = H - 100


def unfold(f, sign):
    lower = f[..., J0:, :]
    upper = torch.flip(lower, dims=(-2, -1))
    return torch.cat([lower, upper * sign.view(-1, 1, 1) if sign is not None else upper], -2)


for name, unet, vin, vout in (("ocean", T.ocean_unet(), nat.NETWORK_VECTOR_INPUTS, nat.NETWORK_VECTOR_OUTPUTS),
                              ("ice", T.ice_unet(), icep.VECTOR_INPUTS, icep.VECTOR_OUTPUTS)):
    unet = unet.to(device).double()
    torch.nn.init.normal_(unet.dec3.conv.weight, std=0.1)
    torch.nn.init.normal_(unet.dec3.conv.bias, std=0.1)
    C = unet.enc1.conv.in_channels
    x = torch.randn(2, C, H, W, device=device, dtype=torch.float64)
    s_in = torch.ones(C, device=device, dtype=torch.float64); s_in[vin] = -1
    s_out = torch.ones(unet.dec3.conv.out_channels, device=device, dtype=torch.float64); s_out[vout] = -1
    with torch.no_grad():
        real = unet(x, mask.double())[..., J0:, :]
        unf = unet(unfold(x, s_in), unfold(mask.double(), None))
    near, far = unf[..., :100, :], unf[..., 100:, :]
    ocean = mask[0, 0, J0:].bool()
    rms = real[:, :, ocean].pow(2).mean().sqrt()
    for lab, rows in (("rows 260-279", slice(60, 80)), ("rows 280-294", slice(80, 95)), ("rows 295-299", slice(95, 100))):
        d = (near - real)[..., rows, :][:, :, ocean[rows]]
        print(f"{name} {lab}: max |unfolded - padded| / rms = {float(d.abs().max() / rms):.2e}")
    # and the far half is the near half turned, times the output signs
    d = (far - torch.flip(near, (-2, -1)) * s_out.view(-1, 1, 1))[:, :, torch.flip(ocean, (0, 1))]
    print(f"{name} far half = rot180(near) x signs: max dev / rms = {float(d.abs().max() / rms):.2e}")
