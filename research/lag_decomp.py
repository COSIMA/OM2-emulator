"""Why does the coupler on ACCESS-OM2's own state give ~-0.9 W/m2 and ~-7 kg/m2/yr too little into the ocean?
On the true state, coupler flux - ACCESS-OM2 flux = B(true surface of t, as anomaly on t+1's climatology) - B(true surface of t+1)
(+ restoring, zero net). Decompose B's ocean totals over 2005-02..2018-12 by which surface variable is lagged, and
test a surface without the same-month covariance: SST of t+1 but shuffled by a year (same month of year)."""
import json
from pathlib import Path
import numpy as np
REPO = Path("/software/projects/pawsey0364/txs156/OM2-emulator")
cells = [''.join(c['source']) for c in json.load(open(REPO / "notebooks" / "Ocean_Emulator_UNet.ipynb"))['cells']]
g = {"__name__": "lag"}
for i in (2, 4, 6, 7, 9, 10, 12, 13):
    exec(cells[i], g)
torch, DEVICE, P = g["torch"], g["DEVICE"], g["PROGNOSTIC"]
coupler, state_z, mi = g["coupler"].to(DEVICE), g["state_z"], g["month_index"]
ch = coupler.surface_channels
area = coupler.cell_area; A = float(area.sum())
lat = torch.as_tensor(g["xr"].open_dataset(g["GRID_PATH"])["geolat_t"].values).flatten()[coupler.ocean_index.cpu()].numpy()
months = list(range(mi["2005-02"], mi["2018-12"] + 1))
def surf(t):
    return state_z[t, ch].flatten(1).index_select(-1, coupler.ocean_index.cpu())[None].to(DEVICE).float()
def B(z, t):
    tt = torch.tensor([t], device=DEVICE)
    return coupler._open_ocean(z, tt, coupler.slot[tt])[0]          # (4, cells)
cases = {}
bands = [(-90, -50), (-50, -20), (-20, 20), (20, 50), (50, 90)]
moy = {}
with torch.no_grad():
    for t in months:
        zt, zn = surf(t - 1), surf(t)
        zyear = surf(t - 12) if t - 12 >= 0 else zn                  # same month, a year earlier: no same-month covariance
        mix = lambda a, b, idx: torch.cat([(a if k in idx else b)[:, k:k + 1] for k in range(4)], 1)
        variants = {"true (t+1)": zn, "coupler: all lagged": zt, "lag SST only": mix(zt, zn, [0]),
                    "lag currents only": mix(zt, zn, [1, 2]), "climatology (z=0)": torch.zeros_like(zn),
                    "SST from a year earlier": mix(zyear, zn, [0]),
                    "true + mean anomaly change removed": zn - (zn - zt).mean(-1, keepdim=True)}
        for k, z in variants.items():
            b = B(z, t).double()
            tot = (b[:2] * area).sum(-1).cpu().numpy() / A                 # W/m2, kg/m2/s ocean means
            bb = [(b[:2, (lat >= lo) & (lat < hi)] * area[(lat >= lo) & (lat < hi)]).sum(-1).cpu().numpy() / A for lo, hi in bands]
            cases.setdefault(k, []).append(np.concatenate([tot, np.concatenate(bb)]))
        mo = int(g["months"][t][5:])
        moy.setdefault(mo, []).append((cases["coupler: all lagged"][-1][:2] - cases["true (t+1)"][-1][:2]))
yr = 365.25 * 86400
ref = np.mean(cases["true (t+1)"], 0)
out = {}
for k, v in cases.items():
    d = np.mean(v, 0) - ref
    out[k] = {"heat W/m2 vs true": round(float(d[0]), 3), "FW kg/m2/yr vs true": round(float(d[1] * yr), 2),
              "heat by band (" + ",".join(f"{lo}..{hi}" for lo, hi in bands) + ")": [round(float(x), 3) for x in d[2::2]],
              "FW by band": [round(float(x * yr), 2) for x in d[3::2]]}
out["lag bias by month of year (heat W/m2, FW kg/m2/yr)"] = {m: [round(float(np.mean(v, 0)[0]), 2), round(float(np.mean(v, 0)[1] * yr), 1)] for m, v in sorted(moy.items())}
print(json.dumps(out, indent=1), flush=True)
json.dump(out, open("lag_decomp.json", "w"), indent=1)
