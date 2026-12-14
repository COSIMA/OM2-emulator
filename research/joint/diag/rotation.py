"""Is the ocean network's fold padding (the zipper) consistent in its hidden layers?
The real grid's top 100 rows (200..299) are 'unfolded': above them the same rows mirrored across the fold (rows
299..200, x reversed, vector components negated), so the fold is an ordinary interior line and every layer computes
its features on the far side for real. The trained UNet run on the unfolded patch against the same UNet on the real
grid with its fold padding: at the fold rows the two agree only if the ghost rows the padding supplies (hidden
channels x their declared parity) are what the layer would compute across the fold. Rows 240-260 (far from both the
fold and the patch's cut edge) are the reference. Input: the network's actual input on the first step of 2005-02-01
(captured by a hook), noise channels zero."""
import os, sys, numpy as np, torch
os.environ.setdefault("MODE", "eval")
sys.path.insert(0, "/scratch/pawsey0364/txs156/OM2-emulator/research/joint")
import full as F, train as T
from train import nat, npl, icep

device = torch.device("cuda", 0)
torch.cuda.set_device(device)
grid, normalisation, step, ice, joint, *_ = F.build(device)
s = torch.load(F.RUN / "best.pt", map_location=device, weights_only=False)
T.load_noisy(step.network.tendency_network, {k[len("tendency_network."):]: v for k, v in s["network"].items()})
T.load_noisy(ice.unet, s["ice"])
c = step.coupler
captured = {}
step.network.tendency_network.register_forward_pre_hook(lambda m, a: captured.setdefault("in", a))

days = torch.tensor([F.day_of("2005-02-01"), F.day_of("2005-08-01")])
data = F.Data([2004, 2005], grid, normalisation, device)
loader = T.JointLoader(data, npl.GridTables(grid, device), device)
memory = data.true_start(days, c.to_grid)
l2, frazil, parts = data.ice_start(days, device)
loader.request(days)
di = loader.get()
blocks = memory.ring.unflatten(1, (2, nat.MEMORY_BLOCK_DAYS)).mean(2)
with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
    joint(memory.last2, blocks, l2[:, :18], l2[:, 18:], parts, frazil, npl.step_inputs(di, 0))
x, mask = captured["in"]
x = x.float()
print("network input", tuple(x.shape), "mask", tuple(mask.shape), flush=True)
unet = step.network.tendency_network.unet
H, W = x.shape[-2:]
noise = torch.zeros(x.shape[0], T.NOISE_CHANNELS, H, W, device=device)
xin = torch.cat([x, noise], 1)
vec = torch.ones(xin.shape[1], device=device)
vec[nat.NETWORK_VECTOR_INPUTS] = -1

J0 = H - 100
m2 = mask if mask.dim() == 2 else mask.view(H, W)


def unfold(f, sign):
    """(.., H, W) -> (.., 200, W): rows J0..H-1, then the same rows mirrored across the fold (x reversed) x sign"""
    lower = f[..., J0:, :]
    upper = torch.flip(lower, dims=(-2, -1))
    if sign is not None:
        upper = upper * sign.view(-1, 1, 1)
    return torch.cat([lower, upper], -2)


with torch.no_grad():
    out_real = unet(xin.contiguous(memory_format=torch.channels_last), mask).float()
    xu = unfold(xin, vec)
    mu = unfold(m2.float(), None).to(mask.dtype)
    if mask.dim() != 2:
        mu = mu.view(*mask.shape[:-2], *mu.shape[-2:])
    out_unf = unet(xu.contiguous(memory_format=torch.channels_last), mu).float()

real = out_real[..., J0:, :]                       # rows 200..299
unf = out_unf[..., :100, :]
ocean = m2[J0:, :].bool()
names = ["heat", "salt", "SST", "SSS", "u", "v", "face heat", "face salt"]
bands = {"rows 240-260 (reference)": range(40, 61), "rows 285-294": range(85, 95), "row 295": [95], "row 296": [96],
         "row 297": [97], "row 298": [98], "row 299 (fold)": [99]}
print("\n|unfolded - fold-padded| / rms(fold-padded output), per output channel (0 = the padding is exact)")
print(f"{'':26s}" + "".join(f"{n:>11s}" for n in names))
for lab, rows in bands.items():
    rows = list(rows)
    vals = []
    for k in range(len(names)):
        m = ocean[rows]
        d = (unf[:, k, rows] - real[:, k, rows])[:, m]
        r = real[:, k][:, ocean]
        vals.append(float(d.pow(2).mean().sqrt() / r.pow(2).mean().sqrt()))
    print(f"{lab:26s}" + "".join(f"{v:11.3f}" for v in vals))
print("\nthe runaway cells (u, v outputs): fold-padded / unfolded")
for j, i in [(298, 338), (298, 339), (299, 336), (299, 337), (299, 22), (299, 23)]:
    print(f"({j},{i}) u {float(real[0, 4, j - J0, i]):+.3f} / {float(unf[0, 4, j - J0, i]):+.3f}   "
          f"v {float(real[0, 5, j - J0, i]):+.3f} / {float(unf[0, 5, j - J0, i]):+.3f}")
