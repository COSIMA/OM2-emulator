"""Inference-only, research-informed tests on one checkpoint (50-year coupled RYF control; coupled_rollout's loop).
FILTER is 'none', 'lap:K' or 'bih:K': after the network and before the budget constraint, the predicted state z is
smoothed by a land-aware (no-flux at coasts, zonally periodic) Laplacian, z += K*L(z), or biharmonic, z -= K*L(L(z))
(CREDIT / McCabe et al.: scale-selective dissipation). Usage: infer_tests.py NAME WEIGHTS FILTER"""
import json, sys, time
from pathlib import Path
import numpy as np
REPO = Path("/software/projects/pawsey0364/txs156/OM2-emulator")
name, weights, filt = sys.argv[1], sys.argv[2], sys.argv[3]
cells = [''.join(c['source']) for c in json.load(open(REPO / "notebooks" / "Ocean_Emulator_UNet.ipynb"))['cells']]
g = {"__name__": "infer"}
for i in (2, 4, 6, 7, 9, 10, 12, 13, 16, 17, 18):
    exec(cells[i], g)
torch, DEVICE, P = g["torch"], g["DEVICE"], g["PROGNOSTIC"]; n = len(P)
model = g["model"]; model.load_state_dict(torch.load(weights, map_location="cpu")); model = model.to(DEVICE).eval()
coupler, constraint = g["coupler"].to(DEVICE), g["constraint"].to(DEVICE)
state_z, mask, state_std, area = g["state_z"], g["mask"], g["state_std"], g["area"]
ocean = (mask > 0).to(DEVICE).float()

# neighbour weights: 1 where both cells are ocean (no flux through coasts); zonally periodic, closed at N/S edges
def shift(x, d, dim):
    return torch.roll(x, d, dim)
wE = ocean * shift(ocean, -1, -1); wW = ocean * shift(ocean, 1, -1)
wN = ocean * shift(ocean, -1, -2); wN[-1] = 0
wS = ocean * shift(ocean, 1, -2); wS[0] = 0
def lap(z):
    return (wE * (shift(z, -1, -1) - z) + wW * (shift(z, 1, -1) - z) + wN * (shift(z, -1, -2) - z) + wS * (shift(z, 1, -2) - z))
kind, K = (filt.split(":")[0], float(filt.split(":")[1])) if filt != "none" else ("none", 0.0)
def smooth(z):
    if kind == "lap": return z + K * lap(z)
    if kind == "bih": return z - K * lap(lap(z))
    return z

mi, YEARS = g["month_index"], 50
first, last = mi[g["CONTROL_YEAR"][0]], mi[g["CONTROL_YEAR"][1]]
targets = list(range(first + 1, last + 2)) * YEARS
state = state_z[first - 1: first + 1].flatten(0, 1)[None].to(DEVICE)
prev = torch.full((1,), first, device=DEVICE)
tot_prev = torch.as_tensor(g["saved"]["forcing_total"][first], device=DEVICE).double()[None]
largest, totals, yearly, acc = [], [], [], 0
t0 = time.time()
with torch.no_grad():
    for k, target in enumerate(targets):
        target = torch.full_like(prev, target)
        latest = state[:, -n:]
        forcing, tot = coupler(latest, target)
        pred = model(state, forcing, coupler.mask)
        pred = smooth(pred.float()) * ocean
        pred = constraint(pred, latest, prev, target, tot_prev, tot)
        state = torch.cat([state[:, n:], pred.to(state.dtype)], 1)
        prev, tot_prev = target, tot
        z = pred[0].float().cpu()
        largest.append(z.abs().masked_fill(mask == 0, 0).amax((1, 2)).numpy())
        totals.append((z * state_std[targets[k]] * area).sum((1, 2)).numpy())
        acc = acc + z
        if (k + 1) % 12 == 0: yearly.append((acc / 12).half().numpy()); acc = 0
        if not torch.isfinite(z).all(): break
largest, totals = np.array(largest), np.array(totals)
truth_months = torch.tensor(targets[:12])
np.savez_compressed(Path(__file__).parent / f"infer_{name}_{filt.replace(':', '')}.npz", largest_z=largest, total=totals,
                    yearly_z=np.array(yearly), prognostic=np.array(P))
above = np.nonzero(largest.max(1) > 20)[0]
print(f"RESULT {name} {filt}: |z|>20 first in year {round((above[0] + 1) / 12, 2) if len(above) else '>50'}"
      + (f" ({P[int(largest[above[0]].argmax())]})" if len(above) else "")
      + f"; largest |z| year 10/50: {largest[108:120].max() if len(largest) >= 120 else 'n/a':.4} / "
      + f"{largest[-12:].max():.4}; {time.time() - t0:.0f} s", flush=True)
