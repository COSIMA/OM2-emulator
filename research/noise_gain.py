"""One-step noise gain (Lehmann et al.-style contraction test). From ACCESS-OM2's true states of 24 months in
2005-2006, add noise eps (z units, ocean only, both input months) and compare the prediction with the unperturbed one.
Gain = ||pred(x+eps) - pred(x)|| / ||eps||, per variable and per zonal wavenumber. The network predicts
x_t + UNet(...), so the identity alone gives gain 1: a stable model should give < 1 at the grid scale.
Noise: 'white' (grid-scale), 'smooth' (white smoothed over ~8 cells). Usage: noise_gain.py NAME WEIGHTS"""
import json, sys
from pathlib import Path
import numpy as np
REPO = Path("/software/projects/pawsey0364/txs156/OM2-emulator")
name, weights = sys.argv[1], sys.argv[2]
cells = [''.join(c['source']) for c in json.load(open(REPO / "notebooks" / "Ocean_Emulator_UNet.ipynb"))['cells']]
g = {"__name__": "gain"}
for i in (2, 4, 6, 7, 9, 10, 12, 13, 16, 17, 18):
    exec(cells[i], g)
torch, DEVICE, P = g["torch"], g["DEVICE"], g["PROGNOSTIC"]; n = len(P)
model = g["model"]; model.load_state_dict(torch.load(weights, map_location="cpu")); model = model.to(DEVICE).eval()
coupler, constraint, state_z, mask = g["coupler"].to(DEVICE), g["constraint"].to(DEVICE), g["state_z"], g["mask"]
ocean = (mask > 0).to(DEVICE).float()
fs = g["saved"]["forcing_total"]
gen = torch.Generator(device=DEVICE).manual_seed(0)
def noise(kind, shape):
    e = torch.randn(shape, device=DEVICE, generator=gen)
    if kind == "smooth":
        k = torch.ones(1, 1, 9, 9, device=DEVICE) / 81
        e = torch.nn.functional.conv2d(e.reshape(-1, 1, *shape[-2:]), k, padding=4).reshape(shape)
    e = e * ocean
    return 0.1 * e / e.pow(2).sum((-1, -2), keepdim=True).div(ocean.sum()).sqrt()     # rms 0.1 per channel
def step(state, t):
    latest = state[:, -n:]; target = torch.full((1,), t, device=DEVICE); prev = target - 1
    forcing, tot = coupler(latest, target)
    pred = model(state, forcing, coupler.mask)
    return constraint(pred.float(), latest, prev, target, torch.as_tensor(fs[t - 1], device=DEVICE).double()[None], tot)
res = {}
months = range(g["month_index"]["2005-02"], g["month_index"]["2005-02"] + 24)
with torch.no_grad():
    for kind in ("white", "smooth"):
        num, den, spec_num, spec_den = 0, 0, 0, 0
        for t in months:
            x = state_z[t - 2: t].flatten(0, 1)[None].to(DEVICE).float()
            e1 = noise(kind, (1, n, *mask.shape)); eps = torch.cat([e1, e1], 1)      # same noise in both input months
            d = (step(x + eps, t) - step(x, t)) * ocean
            num = num + d.pow(2).sum((-1, -2))[0]; den = den + e1.pow(2).sum((-1, -2))[0]
            spec_num = spec_num + torch.fft.rfft(d[0], dim=-1).abs().pow(2).sum(-2)
            spec_den = spec_den + torch.fft.rfft(e1[0], dim=-1).abs().pow(2).sum(-2)
        gain = (num / den).sqrt().cpu().numpy()
        sg = (spec_num / spec_den).sqrt().cpu().numpy()                          # (n, wavenumbers)
        res[kind] = {"gain": dict(zip(P, gain.round(3).tolist())),
                     "gain_k<10": sg[:, 1:10].mean(1).round(3).tolist(), "gain_k30-90": sg[:, 30:90].mean(1).round(3).tolist(),
                     "gain_k>90": sg[:, 90:].mean(1).round(3).tolist()}
        np.save(Path(__file__).parent / f"gainspec_{name}_{kind}.npy", sg)
json.dump(res, open(Path(__file__).parent / f"gain_{name}.json", "w"), indent=1)
print("RESULT", name, json.dumps(res), flush=True)
