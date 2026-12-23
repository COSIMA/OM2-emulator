"""Items 2-3 diagnostics with the src GridScaleDissipation (0.02), stage-2 network.
(A) 2005-02 -> 2018-12 coupled hindcast: where the heat/freshwater trend gap comes from. Per month, ocean totals of
    content change and flux: ACCESS-OM2's content, ACCESS-OM2's flux, the coupler's flux on ACCESS-OM2's state,
    the coupler's flux on the emulator's state (= the emulator's content change, by the constraint).
    Also per-cell interannual std of yearly means (detrended), emulator vs ACCESS-OM2 IAF.
(B) 50-year RYF control: per-cell std of the annual means of years 31-50 against ACCESS-OM2 RYF 2660-2679."""
import json, sys
from pathlib import Path
import numpy as np
REPO = Path("/software/projects/pawsey0364/txs156/OM2-emulator")
sys.path.insert(0, str(REPO / "src"))
from Experiment.constraints import GridScaleDissipation
cells = [''.join(c['source']) for c in json.load(open(REPO / "notebooks" / "Ocean_Emulator_UNet.ipynb"))['cells']]
g = {"__name__": "d23"}
for i in (2, 4, 6, 7, 9, 10, 12, 13, 16, 17, 18):
    exec(cells[i], g)
torch, DEVICE, P, xr = g["torch"], g["DEVICE"], g["PROGNOSTIC"], g["xr"]; n = len(P)
W = REPO / "runs/unet_coupled_restoring_seed42/deterministic/weights.pt"
model = g["model"]; model.load_state_dict(torch.load(W, map_location="cpu")); model = model.to(DEVICE).eval()
coupler, constraint = g["coupler"].to(DEVICE), g["constraint"].to(DEVICE)
state_z, mask, state_std, state_mean, area, saved = g["state_z"], g["mask"], g["state_std"], g["state_mean"], g["area"], g["saved"]
diss = GridScaleDissipation(mask, 0.02).to(DEVICE)
ocean = mask > 0; oa = (area * ocean).double(); A = float(oa.sum())
mi = g["month_index"]; secs = saved["month_seconds"]
H, FW = P.index("ocean_heat_content_2d"), P.index("ocean_freshwater_content_2d")
FH, FF = g["FORCING"].index("total_surface_heat_flx"), g["FORCING"].index("ocean_freshwater_flux")
def content(z, t, c):   # physical ocean total of channel c
    return float(((z[c].double() * state_std[t, c].double() + state_mean[t, c].double()) * oa).sum())
def rollout(start, targets, keep_maps=None):
    state = state_z[start - 1: start + 1].flatten(0, 1)[None].to(DEVICE)
    prev = torch.full((1,), start, device=DEVICE)
    tp = torch.as_tensor(saved["forcing_total"][start], device=DEVICE).double()[None]
    out_c, out_f, maps = [], [], []
    with torch.no_grad():
        for k, t in enumerate(targets):
            tt = torch.full_like(prev, t); latest = state[:, -n:]
            forcing, tot = coupler(latest, tt)
            pred = constraint(diss(model(state, forcing, coupler.mask)), latest, prev, tt, tp, tot)
            state = torch.cat([state[:, n:], pred.to(state.dtype)], 1); prev, tp = tt, tot
            z = pred[0].float().cpu()
            out_c.append([content(z, t, H), content(z, t, FW)]); out_f.append(tot[0].cpu().numpy())
            if keep_maps is not None and k >= keep_maps:
                maps.append((z * state_std[t] + state_mean[t]).numpy())     # physical full fields
    return np.array(out_c), np.array(out_f), maps
res = {}
# ---------------- (A) hindcast ----------------
start, end = mi["2005-02"], mi["2018-11"] + 1
targets = list(range(start + 1, end + 1))
ce, fe, maps_e = rollout(start, targets, keep_maps=-10**9)
ct = np.array([[content(state_z[t], t, H), content(state_z[t], t, FW)] for t in targets])
c0 = [content(state_z[start], start, H), content(state_z[start], start, FW)]
ft = np.array([saved["forcing_total"][t].numpy() for t in [start] + targets])
fc = [saved["forcing_total"][start].numpy()]
with torch.no_grad():
    for t in targets:
        _, tot = coupler(state_z[t - 1: t].to(DEVICE), torch.tensor([t], device=DEVICE)); fc.append(tot[0].cpu().numpy())
fc = np.array(fc); fe = np.concatenate([ft[:1], fe])
s = np.array([float(secs[t]) for t in [start] + targets])
def integral(F, f):     # trapezoid of month-centre fluxes, as the constraint does
    return float((0.5 * (F[:-1, f] * s[:-1] + F[1:, f] * s[1:])).sum())
yrs = len(targets) / 12
for name, c, f, unit, conv in [("heat", 0, FH, "W/m2", 1 / (A * yrs * 365.25 * 86400)), ("freshwater", 1, FF, "kg/m2/yr", 1 / (A * yrs))]:
    res[f"A {name} ({unit}, 2005-02..2018-12 mean)"] = {
        "ACCESS-OM2 content change": (ct[-1, c] - c0[c]) * conv, "integral ACCESS-OM2 flux": integral(ft, f) * conv,
        "integral coupler flux on ACCESS-OM2 state": integral(fc, f) * conv,
        "integral coupler flux on emulator state": integral(fe, f) * conv, "emulator content change": (ce[-1, c] - c0[c]) * conv}
# per-cell interannual std of yearly means (detrended), hindcast years 2005-2018 (13 full Feb-Jan years)
me = np.stack(maps_e)                                     # (months, P, H, W)
mt = np.stack([(state_z[t] * state_std[t] + state_mean[t]).numpy() for t in targets])
def ystd(m):
    ny = len(m) // 12; y = m[:ny * 12].reshape(ny, 12, *m.shape[1:]).mean(1); t = np.arange(ny)[:, None, None, None]
    tm = t - t.mean(); b = (tm * (y - y.mean(0))).sum(0) / (tm ** 2).sum(); return (y - y.mean(0) - b * tm).std(0, ddof=1)
oc = ocean.numpy(); w = oa.numpy()[oc] / A
se, st = ystd(me), ystd(mt)
res["A per-cell detrended interannual std, area mean (emu / ACCESS-OM2 IAF)"] = {
    p: [float((se[v][oc] * w).sum()), float((st[v][oc] * w).sum())] for v, p in enumerate(P)}
res["A per-cell std ratio emu/OM2, area-weighted median"] = {}
for v, p in enumerate(P):
    r = se[v][oc] / np.maximum(st[v][oc], 1e-30); o = np.argsort(r); cw = np.cumsum(w[o])
    res["A per-cell std ratio emu/OM2, area-weighted median"][p] = float(r[o][np.searchsorted(cw, 0.5)])
np.savez_compressed("diag23_hindcast_std.npz", emu=se, om2=st, prognostic=np.array(P))
print(json.dumps(res, indent=1), flush=True)
# ---------------- (B) RYF control ----------------
first, last = mi[g["CONTROL_YEAR"][0]], mi[g["CONTROL_YEAR"][1]]
ctl = list(range(first + 1, last + 2)) * 50
_, _, maps_c = rollout(first, ctl, keep_maps=30 * 12)
mc = np.stack(maps_c); yc = mc.reshape(20, 12, *mc.shape[1:]).mean(1); sc = yc.std(0, ddof=1)
ryf = xr.open_dataset("/software/projects/pawsey0364/txs156/OM2-emulator-data/data/ryf_benchmark/ryf9091_maps_interannual_std_2660_2679.nc")
pairs = {"sst": "sst", "sss": "sss", "u_surf": "u_surf", "v_surf": "v_surf", "ocean_heat_content_2d": "column_heat"}
res2 = {}
for p, q in pairs.items():
    a = sc[P.index(p)]; b = np.asarray(ryf[q].values, dtype=float)
    ok = oc & np.isfinite(b); ww = oa.numpy()[ok] / oa.numpy()[ok].sum()
    r = a[ok] / np.maximum(b[ok], 1e-30); o = np.argsort(r); cw = np.cumsum(ww[o])
    res2[p] = {"area-mean std emu": float((a[ok] * ww).sum()), "area-mean std RYF": float((b[ok] * ww).sum()),
               "median ratio": float(r[o][np.searchsorted(cw, 0.5)]),
               "frac area ratio<0.5": float(ww[r < 0.5].sum()), "frac area ratio>2": float(ww[r > 2].sum())}
np.savez_compressed("diag23_control_std.npz", emu=sc, prognostic=np.array(P))
print("B", json.dumps(res2, indent=1), flush=True)
json.dump({"A": res, "B": res2}, open("diag23.json", "w"), indent=1)
