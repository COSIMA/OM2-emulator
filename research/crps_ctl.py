"""50-year RYF control of the CRPS (stochastic) network, with/without the src GridScaleDissipation (0.02):
largest |z|, and per-cell std of the annual means of years 31-50 against ACCESS-OM2 RYF 2660-2679.
Usage: crps_ctl.py SEED STRENGTH"""
import json, sys
from pathlib import Path
import numpy as np
REPO = Path("/software/projects/pawsey0364/txs156/OM2-emulator")
sys.path.insert(0, str(REPO / "src"))
from Experiment.constraints import GridScaleDissipation
seed, K = int(sys.argv[1]), float(sys.argv[2])
uc = [''.join(c['source']) for c in json.load(open(REPO / "notebooks" / "Ocean_Emulator_UNet.ipynb"))['cells']]
cc = [''.join(c['source']) for c in json.load(open(REPO / "notebooks" / "Ocean_Emulator_UNet_CRPS.ipynb"))['cells']]
g = {"__name__": "crps"}
for i in (2, 4, 6, 7, 9, 10, 12, 13, 16):
    exec(uc[i], g)
exec(next(s for s in cc if "def load_trunk" in s), g)
torch, DEVICE, P, xr = g["torch"], g["DEVICE"], g["PROGNOSTIC"], g["xr"]; n = len(P)
n_inputs = 2 * n + 4
unet = g["UNet"](input_channel_count=n_inputs + 4, output_channel_count=n, width_multiplier=4, width_channel_count=n_inputs)
model = g["ForwardEmulator"](unet, n_prognostic=n, noise_channels=4).to(DEVICE)
model.load_state_dict(torch.load(REPO / f"runs/unet_crps_coupled_restoring_seed{seed}/crps_ensemble/weights.pt", map_location="cpu")); model.eval()
coupler, constraint = g["coupler"].to(DEVICE), g["constraint"].to(DEVICE)
state_z, mask, state_std, state_mean, area, saved = g["state_z"], g["mask"], g["state_std"], g["state_mean"], g["area"], g["saved"]
diss = GridScaleDissipation(mask, K).to(DEVICE)
ocean = mask > 0; oa = (area * ocean).double().numpy()
mi = g["month_index"]; first, last = mi[g["CONTROL_YEAR"][0]], mi[g["CONTROL_YEAR"][1]]
ctl = list(range(first + 1, last + 2)) * 50
torch.manual_seed(0)
state = state_z[first - 1: first + 1].flatten(0, 1)[None].to(DEVICE)
prev = torch.full((1,), first, device=DEVICE); tp = torch.as_tensor(saved["forcing_total"][first], device=DEVICE).double()[None]
largest, ys, acc = [], [], 0
with torch.no_grad():
    for k, t in enumerate(ctl):
        tt = torch.full_like(prev, t); latest = state[:, -n:]
        forcing, tot = coupler(latest, tt)
        pred = constraint(diss(model(state, forcing, coupler.mask)), latest, prev, tt, tp, tot)
        state = torch.cat([state[:, n:], pred.to(state.dtype)], 1); prev, tp = tt, tot
        z = pred[0].float().cpu()
        largest.append(float(z.abs().masked_fill(~ocean, 0).max()))
        if not np.isfinite(largest[-1]): break
        if k >= 30 * 12:
            acc = acc + (z * state_std[t] + state_mean[t]).numpy()
            if (k + 1) % 12 == 0: ys.append(acc / 12); acc = 0
largest = np.array(largest); above = np.nonzero(largest > 20)[0]
out = {"years_to_20": round((above[0] + 1) / 12, 2) if len(above) else ">50", "largest_last_year": float(largest[-12:].max())}
if len(ys) == 20:
    sc = np.stack(ys).std(0, ddof=1)
    ryf = xr.open_dataset("/software/projects/pawsey0364/txs156/OM2-emulator-data/data/ryf_benchmark/ryf9091_maps_interannual_std_2660_2679.nc")
    oc = ocean.numpy()
    for p, q in {"sst": "sst", "sss": "sss", "u_surf": "u_surf", "v_surf": "v_surf", "ocean_heat_content_2d": "column_heat"}.items():
        a = sc[P.index(p)]; b = np.asarray(ryf[q].values, float); ok = oc & np.isfinite(b); w = oa[ok] / oa[ok].sum()
        r = a[ok] / np.maximum(b[ok], 1e-30); o = np.argsort(r)
        out[p] = {"std emu": float((a[ok] * w).sum()), "std RYF": float((b[ok] * w).sum()), "median ratio": float(r[o][np.searchsorted(np.cumsum(w[o]), 0.5)])}
print("RESULT crps seed", seed, "K", K, json.dumps(out), flush=True)
