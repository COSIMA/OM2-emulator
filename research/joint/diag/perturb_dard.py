"""Does the emulator damp or amplify a small velocity perturbation, at the Dardanelles mouth (one-corner cells) against elsewhere?
Twin free runs of 30 days from ACCESS-OM2 / CICE's state on 2005-02-01, all rows given the same noise (so twins differ
only by the perturbation): row 0 the control; rows 1-3 the same with u, v + EPS (z) at 4 fold cells (the free runs'
runaway cells), 4 Arctic cells off the fold, 4 equatorial cells. Rows 4-7 the same four with CICE's ice-ocean stress
prescribed (no ice-stress feedback). Each day: the twin's rms difference from its control near the perturbed cells,
and the largest anywhere."""
import os, sys, numpy as np, torch
os.environ.setdefault("MODE", "eval")
sys.path.insert(0, "/scratch/pawsey0364/txs156/OM2-emulator/research/joint")
import full as F, train as T
from train import nat, npl, icep

EPS, DAYS = 0.5, 60
device = torch.device("cuda", 0)
torch.cuda.set_device(device)
torch.manual_seed(0)


def same_noise(self, x, mask):        # one noise field for every row
    noise = torch.randn(1, T.NOISE_CHANNELS, *x.shape[-2:], device=x.device, dtype=x.dtype).expand(x.shape[0], -1, -1, -1)
    return self.unet(torch.cat([x, noise], 1).contiguous(memory_format=torch.channels_last), mask)


import fast
fast.FastJoint.noise = staticmethod(lambda B, H, W, device: torch.randn(1, T.NOISE_CHANNELS, H, W, device=device).expand(B, -1, -1, -1))
grid, normalisation, step, ice, joint, *_ = F.build(device)
s = torch.load(F.RUN / "best.pt", map_location=device, weights_only=False)
T.load_noisy(step.network.tendency_network, {k[len("tendency_network."):]: v for k, v in s["network"].items()})
T.load_noisy(ice.unet, s["ice"])
c = step.coupler
VARIANT = os.environ.get("VARIANT", "")
if VARIANT == "nofoldflux":        # the transport limiter's flux across the fold switched off
    _transports = step.faces.transports
    def no_fold(*a):
        e, n, f = _transports(*a)
        return e, n, torch.zeros_like(f)
    step.faces.transports = no_fold
elif VARIANT == "nozip":           # the ocean network's fold zipper: +1 for every channel (no sign flip)
    for mod in step.network.tendency_network.modules():
        for b in ("parity1", "parity2", "parity_latent"):
            if hasattr(mod, b):
                getattr(mod, b).fill_(1.0)
print(f"variant: {VARIANT or 'as trained'}", flush=True)
H, W = grid.mask.shape
ocean = grid.mask.astype(bool)


def pick(j0, i0):
    """4 ocean cells nearest (j0, i0) along the row band"""
    out = []
    for dj in (0, -1, 1, -2, 2):
        for di in range(-6, 7):
            j, i = j0 + dj, (i0 + di) % W
            if 0 <= j < H and ocean[j, i] and (j, i) not in out:
                out.append((j, i))
            if len(out) == 4:
                return out
    return out


sites = {"dardanelles": [(207, 304), (207, 305), (206, 304), (206, 305)], "arctic": pick(275, 338), "equator": pick(150, 200)}
print("perturbed cells:", sites, flush=True)
B = 8
d0 = F.day_of("2005-02-01")
days = torch.full((B,), d0)
data = F.Data([2004, 2005], grid, normalisation, device)
loader = T.JointLoader(data, npl.GridTables(grid, device), device)
stT = torch.load(T.ROOT / "ice" / "strocnT_2005.pt", weights_only=False, mmap=True)["strocnT"]
y0 = nat.year_start_step(2005)

memory = data.true_start(days, c.to_grid)
last2 = memory.last2.clone()
for r, name in ((1, "dardanelles"), (2, "arctic"), (3, "equator"), (5, "dardanelles"), (6, "arctic"), (7, "equator")):
    for j, i in sites[name]:
        last2[r, [4, 5, 10, 11], j, i] += EPS
memory.last2 = last2
l2, frazil, parts = data.ice_start(days, device)
ice_prev, ice_cur = l2[:, :18], l2[:, 18:]
prescribed = torch.tensor([False] * 4 + [True] * 4, device=device)


def near(sites_, r=6):
    m = np.zeros((H, W), bool)
    for j, i in sites_:
        for jj in range(max(0, j - r), min(H, j + r + 1)):
            for ii in range(i - r, i + r + 1):
                m[jj, ii % W] = True
                if j >= H - 3:                          # and across the fold: column i <-> W - 1 - i
                    m[jj, (W - 1 - ii) % W] = True
    return torch.as_tensor(m & ocean, device=device)


masks = {name: near(v) for name, v in sites.items()}
print(f"{'day':>4} " + " ".join(f"{lab:>22s}" for lab in
      ["dardanelles", "arctic", "equator", "fold, CICE stress", "arctic, CICE stress", "equator, CICE stress"]), flush=True)
print(f"{'':>4} " + " ".join(f"{'near u,v / max':>22s}" for _ in range(6)), flush=True)
loader.request(days)
with torch.no_grad():
    for day in range(DAYS):
        di = loader.get()
        if day + 1 < DAYS:
            loader.request(days + day + 1)
        blocks = memory.ring.unflatten(1, (2, nat.MEMORY_BLOCK_DAYS)).mean(2)
        for k in range(nat.STEPS_PER_DAY):
            inputs = npl.step_inputs(di, k)
            rows = (inputs["steps"][:1] - 1 - y0).cpu()
            a = ice_cur[:, icep.A].sum(1).clamp(0, 1).float()
            cice = a[:, None] * stT[rows].to(device).float()
            parts = parts.clone()
            parts[:, 4:6] = torch.where(prescribed[:, None, None], cice, parts[:, 4:6].float()).to(parts.dtype)
            with torch.autocast("cuda", dtype=torch.float16):
                pred, ice_new, parts, _, frazil = joint(memory.last2, blocks, ice_prev, ice_cur, parts, frazil, inputs)
            pred = pred.float()
            memory = memory.advance(pred, inputs["steps"], c)
            ice_prev, ice_cur = ice_cur, ice_new
        z = memory.last2[:, -6:].float()                                         # (B, 6, H, W) end of the day
        out = []
        for r, ctl, name in ((1, 0, "dardanelles"), (2, 0, "arctic"), (3, 0, "equator"), (5, 4, "dardanelles"), (6, 4, "arctic"),
                             (7, 4, "equator")):
            diff = (z[r, 4:6] - z[ctl, 4:6])
            m = masks[name]
            out.append(f"{float(diff[:, m].pow(2).mean().sqrt()):9.3f} /{float(diff.nan_to_num(0).abs().max()):9.3f}")
        if day < 5 or (day + 1) % 5 == 0:
            print(f"{day + 1:4d} " + " ".join(f"{o:>22s}" for o in out), flush=True)
