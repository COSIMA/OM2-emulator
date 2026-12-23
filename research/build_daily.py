"""Build the daily emulator's two caches: the daily fields (CPU) and the daily coupler's per-day inputs (GPU)."""
import time
from pathlib import Path
import numpy as np, torch, xarray as xr
import sys; sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment.daily import build_daily_fields, build_daily_coupler_inputs, STATE

DATA = Path("/software/projects/pawsey0364/txs156/OM2-emulator-data/data")
CACHE = Path("/scratch/pawsey0364/txs156/OM2-emulator/cache")
FIELDS, INPUTS = CACHE / "daily_fields_v5.pt", CACHE / "daily_coupler_v4.pt"
t = time.time()
if not FIELDS.exists():
    build_daily_fields(DATA / "1deg_ocean_heat_emulator_data_v5.nc", FIELDS, processes=16)
    print(f"fields built in {(time.time() - t) / 60:.1f} min", flush=True)
fields = torch.load(FIELDS, weights_only=False, mmap=True)
print({k: (tuple(v.shape), str(v.dtype)) for k, v in fields.items() if torch.is_tensor(v)}, flush=True)
print("flux_scale", fields["flux_scale"].tolist(), "| days", len(fields["dates"]), fields["dates"][0], fields["dates"][-1], "| months", len(fields["months"]))
z = fields["state_z"]
for k, name in enumerate(STATE):
    zk = z[::7, k]
    print(f"{name:28s} z mean {zk.mean():6.3f} std {zk.std():5.3f} max|z| {zk.abs().max():6.1f} finite {torch.isfinite(zk).all().item()}", flush=True)

weather = torch.load("/tmp/om2-emulator/coupler_weather_all_v1.pt", weights_only=False, mmap=True)
assert weather["months"] == fields["months"]
cells = fields["ocean_index"].numpy()
woa = np.nan_to_num(xr.open_dataset(DATA / "mom_inputs/salt_sfc_restore.nc", decode_times=False)["salt"].values).reshape(12, -1)[:, cells]
t = time.time()
inputs = torch.load(INPUTS, weights_only=False, mmap=True) if INPUTS.exists() else build_daily_coupler_inputs(fields, weather["atmosphere"], woa, weather["top_cell_mass"].numpy(), INPUTS,
                                    torch.device("cuda:0"), surface_channels=[STATE.index(v) for v in ("sst", "u_surf", "v_surf", "sss")])
print(f"coupler inputs built in {(time.time() - t) / 60:.1f} min; forcing_scale {inputs['forcing_scale'].tolist()}", flush=True)
rest = inputs["rest"]
print("rest heat rms", rest[:, 0].pow(2).mean().sqrt().item(), " rest fw rms", rest[:, 1].pow(2).mean().sqrt().item())

# Check: month means of the daily fluxes against the monthly data's (heat: frazil included; freshwater: ice salt flux).
v5 = xr.open_dataset(DATA / "1deg_ocean_heat_emulator_data_v5.nc")
dm = fields["day_month"].numpy()
w = fields["area"].flatten()[fields["ocean_index"]].numpy(); w = w / w.sum()
for k, name in enumerate(("total_surface_heat_flx", "ocean_freshwater_flux")):
    worst, rms, val = 0.0, [], []
    for m in range(0, len(fields["months"]), 37):
        daily = fields["fluxes"][torch.from_numpy(np.flatnonzero(dm == m)), k].numpy().mean(0)
        true = v5[name].values[m + 144].ravel()[cells]          # the monthly file starts in 1958-01
        worst = max(worst, float(np.abs(daily - true).max())); rms.append(float(np.sqrt(((daily - true) ** 2 * w).sum()))); val.append(float(np.sqrt((true ** 2 * w).sum())))
    print(f"monthly mean of daily {name} vs monthly data: max|diff| {worst:.3g}, rms diff {np.mean(rms):.3g} (rms value {np.mean(val):.3g})", flush=True)
