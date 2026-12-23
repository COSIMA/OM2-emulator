"""Daily coupler checks on ACCESS-OM2's own daily surface (2005-2018), and the speed of one daily step."""
import time, json, sys
import numpy as np, torch, xarray as xr
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment.daily import DailyCoupler, FluxFormStep, STATE, DAY_SECONDS
dev = torch.device("cuda:0")
C = "/scratch/pawsey0364/txs156/OM2-emulator/cache/"
fields = torch.load(C + "daily_fields_v4.pt", weights_only=False, mmap=True)
inputs = torch.load(C + "daily_coupler_v3.pt", weights_only=False, mmap=True)
weather = torch.load("/tmp/om2-emulator/coupler_weather_all_v1.pt", weights_only=False, mmap=True)["atmosphere"]
sc = [STATE.index(v) for v in ("sst", "u_surf", "v_surf", "sss")]
coupler = DailyCoupler(fields, inputs, weather, sc, dev)
area = coupler.cell_area; A = area.sum()
dates = fields["dates"]; d0, d1 = dates.index("2005-01-01"), dates.index("2018-12-31")
out = {}
# 1. Fluxes of day d+1 from ACCESS-OM2's surface of day d (lagged, as the emulator), and of day d+1 (unlagged), vs ACCESS-OM2.
lag, same, truth, months = [], [], [], []
taux, tauy = [], []
t = time.time()
with torch.no_grad():
    for first in range(d0, d1, 64):
        days = torch.arange(first, min(first + 64, d1) + 1, device=dev)
        z_prev = coupler.to_grid(fields["state_z"][(days - 1).cpu()].to(dev).float())
        z_now = coupler.to_grid(fields["state_z"][days.cpu()].to(dev).float())
        f_lag = coupler.fluxes(z_prev, days); f_same = coupler.fluxes(z_now, days)
        restoring_free = f_same.clone()
        true = fields["fluxes"][days.cpu()].to(dev).float()
        lag.append(((f_lag[:, :2].double() * area).sum(-1) / A).cpu()); same.append(((f_same[:, :2].double() * area).sum(-1) / A).cpu())
        truth.append(((true.double() * area).sum(-1) / A).cpu()); months.append(coupler.day_month[days].cpu())
        taux.append(f_same[:, 2].cpu()); tauy.append(f_same[:, 3].cpu())
print(f"coupler over {d1 - d0} days in {time.time() - t:.0f} s", flush=True)
lag, same, truth, months = torch.cat(lag), torch.cat(same), torch.cat(truth), torch.cat(months)
yr = 365.25 * 86400
out["daily lag: coupled minus ACCESS-OM2 (heat W/m2, freshwater kg/m2/yr; restoring included in coupled fw)"] = {
    "lagged 1 day": [round(float((lag - truth)[:, 0].mean()), 3), round(float((lag - truth)[:, 1].mean() * yr), 2)],
    "same day (no lag)": [round(float((same - truth)[:, 0].mean()), 3), round(float((same - truth)[:, 1].mean() * yr), 2)]}
# 2. Monthly mean of the daily tau vs ACCESS-OM2's monthly tau_x, tau_y (monthly data v5).
v5 = xr.open_dataset("/software/projects/pawsey0364/txs156/OM2-emulator-data/data/1deg_ocean_heat_emulator_data_v5.nc")
cells = fields["ocean_index"].numpy()
taux, tauy = torch.cat(taux).numpy(), torch.cat(tauy).numpy()
ms = months.numpy()
res = {}
for name, daily in (("tau_x", taux), ("tau_y", tauy)):
    mm = np.stack([daily[ms == m].mean(0) for m in np.unique(ms)])
    tru = v5[name].values[np.unique(ms) + 144].reshape(len(np.unique(ms)), -1)[:, cells]
    w = (area / A).cpu().numpy()
    r2 = 1 - (((mm - tru) ** 2) * w).sum() / (((tru - (tru * w).sum(1, keepdims=True)) ** 2) * w).sum()
    res[name] = {"R2": round(float(r2), 4), "rms diff": float(np.sqrt((((mm - tru) ** 2) * w).sum(1).mean())), "rms value": float(np.sqrt(((tru ** 2) * w).sum(1).mean())),
                 "global-mean diff": float((((mm - tru) * w).sum(1)).mean())}
out["monthly mean of daily coupled tau vs ACCESS-OM2 monthly tau (on ACCESS-OM2's surface, 2005-2018)"] = res
print(json.dumps(out, indent=1), flush=True)

# 3. One flux-form step with an untrained UNet: closure and speed (forward + backward).
nb = json.load(open("/software/projects/pawsey0364/txs156/OM2-emulator/notebooks/Ocean_Emulator_UNet.ipynb"))["cells"]
g = {"__name__": "smoke", "torch": torch, "nn": torch.nn, "F": torch.nn.functional, "np": np, "checkpoint": torch.utils.checkpoint.checkpoint}
exec("".join(nb[16]["source"]), g); exec("".join(nb[17]["source"]), g)
n_in = 2 * 6 + 4
unet = g["UNet"](input_channel_count=n_in, output_channel_count=6, width_multiplier=4, width_channel_count=n_in)
step = FluxFormStep(g["ForwardEmulator"](unet, n_prognostic=6), fields, inputs["forcing_mean"][:, :2]).to(dev)
mask = coupler.mask
day = torch.tensor([dates.index("2010-06-15")], device=dev)
prior = fields["state_z"][[int(day) - 2, int(day) - 1]].to(dev).float()
full = torch.zeros(1, 12, 300 * 360, device=dev); full[:, :, coupler.ocean_index] = prior.reshape(1, 12, -1); prior_full = full.view(1, 12, 300, 360)
_, f_prev = coupler(prior_full[:, :6], day - 1)
forcing, f_next = coupler(prior_full[:, 6:], day)
pred = step(prior_full, forcing, mask, day, f_prev[:, :2], f_next[:, :2])
z = step.at_ocean(pred)
before = (step.column_physical(step.at_ocean(prior_full[:, 6:8]), day - 1) * area).sum(-1)
after = (step.column_physical(z[:, :2], day) * area).sum(-1)
flux = (DAY_SECONDS * 0.5 * (f_prev[:, :2] + f_next[:, :2]).double() * area).sum(-1)
print("closure: (after - before) / flux - 1 =", ((after - before) / flux - 1).tolist(), flush=True)
for B in (1, 4):
    pf = prior_full.repeat(B, 1, 1, 1).requires_grad_(False); d = day.repeat(B)
    torch.cuda.synchronize(); t = time.time()
    for _ in range(10):
        forcing, fn = coupler(pf[:, 6:], d)
        p = step(pf, forcing, mask, d, f_prev[:, :2].repeat(B, 1, 1), fn[:, :2])
        p.pow(2).mean().backward()
    torch.cuda.synchronize(); tg = (time.time() - t) / 10
    with torch.no_grad():
        torch.cuda.synchronize(); t = time.time()
        for _ in range(10):
            forcing, fn = coupler(pf[:, 6:], d); p = step(pf, forcing, mask, d, f_prev[:, :2].repeat(B, 1, 1), fn[:, :2])
        torch.cuda.synchronize(); tn = (time.time() - t) / 10
    print(f"batch {B}: step with grad {tg:.3f} s, no grad {tn:.3f} s", flush=True)

# 4. A training rollout: 5 free days, then June 2010 scored (30 days, with gradients), backward; time and memory.
from Experiment.daily import daily_training_rollout
first = dates.index("2010-06-01") - 5
for B in (1, 4):
    prior = torch.zeros(B, 12, 300 * 360, device=dev)
    prior[:, :, coupler.ocean_index] = fields["state_z"][[first - 2, first - 1]].to(dev).float().reshape(1, 12, -1)
    prior = prior.view(B, 12, 300, 360)
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t = time.time()
    preds, monthly, mlist = daily_training_rollout(step, coupler, prior, first, 5, 30)
    loss = preds[:, :, 2:].pow(2).mean() + ((monthly - monthly.detach().mean()) / 1e9).pow(2).mean()
    loss.backward()
    torch.cuda.synchronize()
    grad = sum(p.grad.abs().sum().item() for p in step.parameters() if p.grad is not None)
    print(f"training rollout B={B}: 5 free + 30 scored days in {time.time() - t:.1f} s, peak GPU {torch.cuda.max_memory_allocated() / 1e9:.1f} GB, "
          f"months {mlist.tolist()}, monthly {tuple(monthly.shape)}, grad sum {grad:.3e}", flush=True)
    step.zero_grad()
