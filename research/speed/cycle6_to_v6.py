"""
A stand-in for the rerun's daily cache, from cycle 6's (daily_fields_v5 + daily_coupler_v4), in the new format, so
the new training can be tested before the rerun exists. Differences from the real thing:
  - the columns are cycle 6's monthly means interpolated to days, and the surface is daily MEANS, not end-of-day
    snapshots (so the flux form does not close against them);
  - the stress is rebuilt: B(ACCESS-OM2's surface of the day before) + the rebuilt ice-ocean stress.
"""
import sys, time
import numpy as np, torch, xarray as xr
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import daily
from Experiment.daily import seasonal_climatology, daily_open_ocean_fluxes, _day_records, RECORDS_PER_DAY

C = "/scratch/pawsey0364/txs156/OM2-emulator/cache/"
D = "/software/projects/pawsey0364/txs156/OM2-emulator-data/data/"
t0 = time.time()
old = torch.load(C + "daily_fields_v5.pt", weights_only=False, mmap=True)
old_coupler = torch.load(C + "daily_coupler_v4.pt", weights_only=False, mmap=True)
weather = torch.load(C + "coupler_weather_all_v1.pt", weights_only=False, mmap=True)["atmosphere"]
device = "cuda"
surface_channels = [2, 4, 5, 3]
T, _, N = old["state_z"].shape
mean = old["state_mean"][:, surface_channels].to(device).float(); std = old["state_std"][:, surface_channels].to(device).float()
doy = old["day_of_year"]; month = old["day_month"].long(); record = RECORDS_PER_DAY * old["day_of_month"].long()
tau = torch.zeros(T, 2, N)
with torch.no_grad():
    for first in range(0, T, 64):
        days = torch.arange(first, min(first + 64, T))
        start = (days - 1).clamp(min=0)
        z = old["state_z"][start][:, surface_channels].to(device).float()
        surface = z * std[doy[start]] + mean[doy[start]]
        records = _day_records(weather, month[days], record[days]).to(device)
        aice = old["aice"][days].to(device).float()
        bulk = daily_open_ocean_fluxes(records, 1.0 - aice, surface[:, :3])
        tau[days] = (bulk[:, 2:] + torch.stack([old["ice_tau_x"][days], old["ice_tau_y"][days]], 1).to(device)).cpu()
print(f"stress rebuilt in {time.time()-t0:.0f} s", flush=True)
dates = np.array(old["dates"], dtype="datetime64[D]")
years = dates.astype("datetime64[Y]").astype(int) + 1970
fit = np.flatnonzero((years >= 1970) & (years <= 2000))
area = old["area"].flatten()[old["ocean_index"]].numpy(); weight = area / area.sum()
flux_mean = [old["flux_mean"][:, 0].numpy(), old["flux_mean"][:, 1].numpy()]
flux_scale = old["flux_scale"].tolist()
for k in range(2):
    m, s = seasonal_climatology(tau[fit, k].numpy(), doy.numpy()[fit])
    flux_mean.append(m); flux_scale.append(float(np.sqrt(((s.astype(np.float64) ** 2) * weight).sum(1).mean())))
new = {key: old[key] for key in ("state_z", "state_mean", "state_std", "aice", "months", "day_month", "day_of_year",
                                  "day_of_month", "dates", "ocean_index", "mask", "area", "latitude", "longitude", "units")}
new["fluxes"] = torch.cat([old["fluxes"].float(), tau], 1)
new["flux_mean"] = torch.from_numpy(np.stack(flux_mean, 1).astype(np.float32))
new["flux_scale"] = torch.tensor(flux_scale, dtype=torch.float32)
new["top_cell_mass"] = old_coupler["top_cell_mass"]
torch.save(new, C + "daily_fields_v6c6.pt")
print(f"fields saved, {time.time()-t0:.0f} s", flush=True)
fields = torch.load(C + "daily_fields_v6c6.pt", weights_only=False, mmap=True)
woa = np.nan_to_num(xr.open_dataset(D + "mom_inputs/salt_sfc_restore.nc", decode_times=False)["salt"].values).reshape(12, -1)[:, fields["ocean_index"].numpy()]
daily.build_daily_coupler_inputs(fields, weather, woa, C + "daily_coupler_v6c6.pt", device, surface_channels)
print(f"coupler inputs saved, {time.time()-t0:.0f} s; forcing scale", torch.load(C + "daily_coupler_v6c6.pt", weights_only=False, mmap=True)["forcing_scale"].tolist(), flush=True)
