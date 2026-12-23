"""Does the filter hurt real signal? (1) On ACCESS-OM2's own states 2005-2018: RMS of the filter's change K*L(z)
against the RMS of the true one-month change, per variable and zonal-wavenumber band. (2) 2005-02 -> 2018-12
coupled hindcast with the filter: global-mean anomaly series of every variable (forced trend and variability vs
ACCESS-OM2) and area-weighted RMSE. Usage: filter_check.py NAME WEIGHTS FILTER [FILTER ...]"""
import json, sys
from pathlib import Path
import numpy as np
REPO = Path("/software/projects/pawsey0364/txs156/OM2-emulator")
name, weights, filters = sys.argv[1], sys.argv[2], sys.argv[3:]
cells = [''.join(c['source']) for c in json.load(open(REPO / "notebooks" / "Ocean_Emulator_UNet.ipynb"))['cells']]
g = {"__name__": "fc"}
for i in (2, 4, 6, 7, 9, 10, 12, 13, 16, 17, 18):
    exec(cells[i], g)
torch, DEVICE, P = g["torch"], g["DEVICE"], g["PROGNOSTIC"]; n = len(P)
model = g["model"]; model.load_state_dict(torch.load(weights, map_location="cpu")); model = model.to(DEVICE).eval()
coupler, constraint = g["coupler"].to(DEVICE), g["constraint"].to(DEVICE)
state_z, mask, state_std, area = g["state_z"], g["mask"], g["state_std"], g["area"]
ocean = (mask > 0).to(DEVICE).float(); oa = (area * (mask > 0)).to(DEVICE).float()
sh = lambda x, d, dim: torch.roll(x, d, dim)
wE = ocean * sh(ocean, -1, -1); wW = ocean * sh(ocean, 1, -1)
wN = ocean * sh(ocean, -1, -2); wN[-1] = 0; wS = ocean * sh(ocean, 1, -2); wS[0] = 0
lap = lambda z: wE * (sh(z, -1, -1) - z) + wW * (sh(z, 1, -1) - z) + wN * (sh(z, -1, -2) - z) + wS * (sh(z, 1, -2) - z)
def filt_change(z, f):
    if f == "none": return torch.zeros_like(z)
    k, K = f.split(":"); K = float(K)
    return K * lap(z) if k == "lap" else -K * lap(lap(z))
mi = g["month_index"]; start, end = mi["2005-02"], mi["2018-11"] + 1
out = {}
rms = lambda x: x.pow(2).mul(oa).sum((-1, -2)).div(oa.sum()).sqrt()
def bands(x):   # rms per zonal-wavenumber band k<10, 10-30, 30-90, >90
    s = torch.fft.rfft(x * ocean, dim=-1).abs().pow(2).sum(-2)
    return torch.stack([s[..., 1:10].sum(-1), s[..., 10:30].sum(-1), s[..., 30:90].sum(-1), s[..., 90:].sum(-1)], -1)
with torch.no_grad():
    for f in filters:
        a, b, ba, bb = 0, 0, 0, 0
        for t in range(start, end):
            z = state_z[t].to(DEVICE)[None]; dz = state_z[t + 1].to(DEVICE)[None] - z
            fc = filt_change(z, f) * ocean
            a = a + rms(fc)[0].pow(2); b = b + rms(dz)[0].pow(2); ba = ba + bands(fc)[0]; bb = bb + bands(dz)[0]
        out[f] = {"filter/true change rms": dict(zip(P, (a / b).sqrt().cpu().numpy().round(3).tolist())),
                  "by band k<10,10-30,30-90,>90": {p: r for p, r in zip(P, (ba / bb).sqrt().cpu().numpy().round(3).tolist())}}
        # hindcast
        state = state_z[start - 1: start + 1].flatten(0, 1)[None].to(DEVICE)
        prev = torch.full((1,), start, device=DEVICE)
        tot_prev = torch.as_tensor(g["saved"]["forcing_total"][start], device=DEVICE).double()[None]
        gm_e, gm_t, err = [], [], []
        for t in range(start + 1, end + 1):
            tt = torch.full_like(prev, t); latest = state[:, -n:]
            forcing, tot = coupler(latest, tt)
            pred = model(state, forcing, coupler.mask).float()
            pred = (pred + filt_change(pred, f)) * ocean
            pred = constraint(pred, latest, prev, tt, tot_prev, tot)
            state = torch.cat([state[:, n:], pred.to(state.dtype)], 1); prev, tot_prev = tt, tot
            std = state_std[t].to(DEVICE); tr = state_z[t].to(DEVICE)
            gm_e.append(((pred[0] * std) * oa).sum((-1, -2)) / oa.sum()); gm_t.append(((tr * std) * oa).sum((-1, -2)) / oa.sum())
            err.append(rms((pred[0] - tr) * std))
        ge, gt, er = torch.stack(gm_e).cpu().numpy(), torch.stack(gm_t).cpu().numpy(), torch.stack(err).cpu().numpy()
        ny = len(ge) // 12; ye, yt = ge[:ny * 12].reshape(ny, 12, n).mean(1), gt[:ny * 12].reshape(ny, 12, n).mean(1)
        ti = np.arange(ny)
        out[f]["hindcast"] = {p: {"trend/dec emu": float(np.polyfit(ti, ye[:, v], 1)[0] * 10), "trend/dec om2": float(np.polyfit(ti, yt[:, v], 1)[0] * 10),
                                  "detr std emu": float(np.std(ye[:, v] - np.polyval(np.polyfit(ti, ye[:, v], 1), ti))),
                                  "detr std om2": float(np.std(yt[:, v] - np.polyval(np.polyfit(ti, yt[:, v], 1), ti))),
                                  "corr yearly": float(np.corrcoef(ye[:, v], yt[:, v])[0, 1]),
                                  "rmse yr1-3": float(er[:36, v].mean()), "rmse yr10-13": float(er[108:156, v].mean())} for v, p in enumerate(P)}
        np.savez_compressed(Path(__file__).parent / f"hind_{name}_{f.replace(':', '')}.npz", gm_emu=ge, gm_om2=gt, rmse=er)
        print("RESULT", name, f, json.dumps(out[f]), flush=True)
json.dump(out, open(Path(__file__).parent / f"filtercheck_{name}.json", "w"), indent=1)
