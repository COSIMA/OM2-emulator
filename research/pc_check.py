"""Predictor-corrector check: one step from ACCESS-OM2's true state, 2005-02..2018-12, stage-2 deterministic network
(with the src dissipation and constraint). Bulk-formula open-ocean flux totals for the surface the coupler sees:
  lagged     true surface of t (the coupler as built)
  corrector  the network's own prediction of t+1 (pass 1), and again from pass 2
against the true surface of t+1 (ACCESS-OM2's concurrent coupling). Also one-step RMSE (z units) of pass 1 and 2."""
import json, sys
from pathlib import Path
import numpy as np
REPO = Path("/software/projects/pawsey0364/txs156/OM2-emulator")
sys.path.insert(0, str(REPO / "src"))
from Experiment.constraints import GridScaleDissipation
uc = [''.join(c['source']) for c in json.load(open(REPO / "notebooks" / "Ocean_Emulator_UNet.ipynb"))['cells']]
g = {"__name__": "pc"}
for i in (2, 4, 6, 7, 9, 10, 12, 13, 16, 17):
    exec(uc[i], g)
torch, DEVICE, P = g["torch"], g["DEVICE"], g["PROGNOSTIC"]; n = len(P); n_inputs = 2 * n + 4
unet = g["UNet"](input_channel_count=n_inputs, output_channel_count=n, width_multiplier=4, width_channel_count=n_inputs)
model = g["ForwardEmulator"](unet, n_prognostic=n).to(DEVICE)
model.load_state_dict(torch.load(REPO / "runs/unet_coupled_restoring_seed42/deterministic/weights.pt", map_location="cpu")); model.eval()
coupler, constraint = g["coupler"].to(DEVICE), g["constraint"].to(DEVICE)
state_z, mask, area2, saved, mi = g["state_z"], g["mask"], g["area"], g["saved"], g["month_index"]
diss = GridScaleDissipation(mask, 0.02).to(DEVICE)
ch, idx = coupler.surface_channels, coupler.ocean_index
area = coupler.cell_area; A = float(area.sum())
ocean = (mask > 0).to(DEVICE); w = (area2.to(DEVICE) * ocean).double(); w = w / w.sum()
def surf(z):                                   # (6,H,W) z -> (1,4,cells)
    return z[ch].flatten(1).index_select(-1, idx)[None].float()
def B(zs, t):
    tt = torch.tensor([t], device=DEVICE)
    b = coupler._open_ocean(zs, tt, coupler.slot[tt])[0].double()
    return (b[:2] * area).sum(-1).cpu().numpy() / A
def step(state, latest, prev, tt, tp, src):
    forcing, tot = coupler(src, tt)
    return constraint(diss(model(state, forcing, coupler.mask)), latest, prev, tt, tp, tot)
res = {k: [] for k in ("true", "lagged", "corrector pass1", "corrector pass2")}; rm = {"pass1": [], "pass2": [], "pass3": []}
moy = {}
with torch.no_grad():
    for t in range(mi["2005-02"], mi["2018-12"] + 1):
        st = state_z[t - 2: t].to(DEVICE); state = st.flatten(0, 1)[None]; latest = st[-1:]
        prev, tt = torch.tensor([t - 1], device=DEVICE), torch.tensor([t], device=DEVICE)
        tp = torch.as_tensor(saved["forcing_total"][t - 1], device=DEVICE).double()[None]
        truth = state_z[t].to(DEVICE)
        p1 = step(state, latest, prev, tt, tp, latest)
        p2 = step(state, latest, prev, tt, tp, p1)
        p3 = step(state, latest, prev, tt, tp, p2)
        for k, z in (("true", truth), ("lagged", st[-1]), ("corrector pass1", p1[0]), ("corrector pass2", p2[0])):
            res[k].append(B(surf(z), t))
        for k, p in (("pass1", p1), ("pass2", p2), ("pass3", p3)):
            rm[k].append((((p[0].float() - truth) ** 2) * w).sum((1, 2)).sqrt().cpu().numpy())
        moy.setdefault(int(g["months"][t][5:]), []).append(np.array([res[k][-1] - res["true"][-1] for k in ("lagged", "corrector pass1", "corrector pass2")]))
yr = 365.25 * 86400; ref = np.mean(res["true"], 0)
out = {k: {"heat W/m2 vs true": round(float(np.mean(v, 0)[0] - ref[0]), 3), "FW kg/m2/yr vs true": round(float((np.mean(v, 0)[1] - ref[1]) * yr), 2)} for k, v in res.items()}
out["one-step RMSE (z), " + ",".join(P)] = {k: [round(float(x), 4) for x in np.mean(v, 0)] for k, v in rm.items()}
out["by month: heat W/m2 [lagged, pass1, pass2]"] = {m: [round(float(x), 2) for x in np.mean(v, 0)[:, 0]] for m, v in sorted(moy.items())}
out["by month: FW kg/m2/yr [lagged, pass1, pass2]"] = {m: [round(float(x * yr), 1) for x in np.mean(v, 0)[:, 1]] for m, v in sorted(moy.items())}
print(json.dumps(out, indent=1), flush=True)
json.dump(out, open("pc_check.json", "w"), indent=1)
