"""Member 0 of the 25-year free run of face_run/best.pt, rerun from 1 January 1981 to its blow-up (13 July 1982,
75.6N 100.6W, heat column |z| 500), logging that cell's column budget every step (daily sums): what drove it."""
import os
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat, native_pool as pool, native_freerun as fr
import xarray as xr

NETWORK = os.environ.get("NETWORK", "/scratch/pawsey0364/txs156/OM2-emulator/native/face_run/best.pt")
OUT = Path(os.environ.get("OUT", "/scratch/pawsey0364/txs156/OM2-emulator/research/archipelago/budget.npz"))
LAT, LON, END = float(os.environ.get("LAT", 75.6)), float(os.environ.get("LON", -100.6)), int(os.environ.get("END", 4580))

rec = {}


def forward(self, prior, forcing_z, steps, fluxes, aice):           # NativeStep.forward as now, recording the cell's terms
    c, S = self.coupler, nat.STEP_SECONDS
    latest = prior[:, -self.n_prognostic:]
    output = self.network(prior, forcing_z, c.mask)
    scale = c.normalisation.tendency_std.to(latest.dtype)[None, :, None, None]
    stepped = latest + scale * output[:, :self.n_prognostic]
    mean_all, std_all = c.normalisation.state(steps)
    sst, sss = (c.at_ocean(stepped[:, [v]]).double()[:, 0] * std_all[:, v] + mean_all[:, v] for v in (2, 3))
    sss_net = sss.clone()
    month = (torch.remainder(steps.double() / nat.STEPS_PER_DAY, 365.2425) / (365.2425 / 12)).long().clamp(0, 11)
    h = self.surface_depth[month]
    anomaly = fluxes.double() - c.normalisation.flux(steps).double()
    heat_a, fw_a, salt_a = (anomaly[:, k] for k in (0, 1, 4))
    sst = sst + S * heat_a / (nat.RHO0 * nat.CP0 * h)
    sss_term = S * (salt_a - sss * fw_a) / (nat.RHO0 * h)
    sss = sss + sss_term
    lo, hi = self.surface_lo[month], self.surface_hi[month]
    sst, sss = torch.clamp(sst, lo[:, 0], hi[:, 0]), torch.clamp(sss, lo[:, 1], hi[:, 1])
    sst = torch.maximum(sst, nat.FREEZING_SLOPE * sss)
    a = aice.double()
    sst = torch.where(a >= nat.ICE_LIMIT_FROM, torch.minimum(sst, nat.FREEZING_SLOPE * sss + nat.ICE_MARGIN[0] + nat.ICE_MARGIN[1] * (1 - a)), sst)
    stepped = stepped.clone()
    stepped[:, 2:3] = c.to_grid(((sst - mean_all[:, 2]) / std_all[:, 2])[:, None].to(stepped.dtype))
    stepped[:, 3:4] = c.to_grid(((sss - mean_all[:, 3]) / std_all[:, 3])[:, None].to(stepped.dtype))
    mean, std = mean_all[:, nat.COLUMNS].double(), std_all[:, nat.COLUMNS].double()
    mean_before, std_before = (x[:, nat.COLUMNS].double() for x in c.normalisation.state(steps - 1))
    col_fluxes = fluxes[:, nat.COLUMN_FLUXES].double()
    flux_mean = c.normalisation.flux(steps)[:, nat.COLUMN_FLUXES].double()
    clim = mean - mean_before - S * flux_mean
    mouth = -S * (col_fluxes - flux_mean) * self.mouth
    prescribed = clim + mouth
    spread = (prescribed * self.area_weight).sum(-1, keepdim=True)
    prescribed = prescribed - spread
    cell_scale = c.normalisation.tendency_std[nat.COLUMNS].double()[None, :, None] * std * c.cell_area.double()
    network = c.at_ocean(self.faces(output[:, nat.COLUMNS], output[:, nat.FACES], c.to_grid(cell_scale))) / c.cell_area.double()
    before = c.at_ocean(latest[:, nat.COLUMNS]).double() * std_before + mean_before
    column = before + S * col_fluxes + prescribed + network
    i = CELL
    rec["terms"] = torch.stack([before[0, :, i], S * col_fluxes[0, :, i], clim[0, :, i], mouth[0, :, i],
                                -spread[0, :, 0], network[0, :, i], column[0, :, i], mean[0, :, i], std[0, :, i],
                                S * flux_mean[0, :, i]], 0)
    rec["surface"] = torch.stack([sst[0, i], sss[0, i]])
    rec["sss_parts"] = torch.stack([sss_net[0, i], sss_term[0, i], h[0, i], a[0, i], salt_a[0, i], fw_a[0, i]])
    out = stepped.clone()
    out[:, nat.COLUMNS] = c.to_grid(((column - mean) / std).to(stepped.dtype))
    return out


nat.NativeStep.forward = forward
TERMS = ["before", "flux", "clim", "mouth", "minus_spread", "network", "after", "mean", "std", "flux_mean_term"]


@torch.no_grad()
def main():
    global CELL
    rank, world, device = pool.setup()
    grid, normalisation, coupler, step, _, _, _ = pool.build(device)
    step.network.load_state_dict(torch.load(NETWORK, map_location=device, weights_only=True))
    step.eval()
    c = coupler
    with xr.open_dataset(pool.GRID_PATH) as g:
        lat = g["geolat_t"].values.ravel()[grid.ocean_cells]
        lon = g["geolon_t"].values.ravel()[grid.ocean_cells]
    dlon = (lon - LON + 180) % 360 - 180
    CELL = int(np.argmin((lat - LAT) ** 2 + (dlon * np.cos(np.radians(LAT))) ** 2))
    print("cell", CELL, lat[CELL], lon[CELL], "area km2", grid.area[CELL] / 1e6, "river mouth", float(step.mouth[CELL]), flush=True)
    near = np.argsort((lat - LAT) ** 2 + (dlon * np.cos(np.radians(LAT))) ** 2)[:9]
    print("nearest 9 cells (lat, lon, river mouth):", [(round(float(lat[k]), 2), round(float(lon[k]), 2), float(step.mouth[k])) for k in near], flush=True)
    dissipation = nat.NativeDissipation(c.mask.cpu(), nat.DISSIPATION).to(device)
    first, _ = fr.year_days(1981, 1982)
    data = pool.TrainData([1980, 1981, 1982], grid, normalisation, device)
    loader = pool.DayLoader(data, pool.GridTables(grid, device), device)
    memory = data.true_start(torch.full((1,), first), c.to_grid)
    days = END - first
    terms = np.zeros((days, 16, 10, 2)); surface = np.zeros((days, 16, 2)); flux = np.zeros((days, 16, 2)); aice = np.zeros((days, 16))
    zcol = np.zeros((days, 16, 6)); zdiss = np.zeros((days, 16, 6)); sss_parts = np.zeros((days, 16, 6))
    loader.request(torch.full((1,), first))
    for d in range(days):
        day_inputs = loader.get()
        if d + 1 < days:
            loader.request(torch.full((1,), first + d + 1))
        for k in range(nat.STEPS_PER_DAY):
            inputs = pool.step_inputs(day_inputs, k)
            with torch.autocast("cuda", dtype=torch.float16):
                forcing, fluxes = c(memory.last2[:, -6:], inputs)
                pred = step(memory.prior(c.to_grid), forcing, inputs["steps"], fluxes, inputs["aice"])
            zcol[d, k] = c.at_ocean(pred.float())[0, :, CELL].cpu().numpy()
            pred = dissipation(pred.float())
            zdiss[d, k] = c.at_ocean(pred)[0, :, CELL].cpu().numpy()
            memory = memory.advance(pred, inputs["steps"], c)
            terms[d, k] = rec["terms"].cpu().numpy(); surface[d, k] = rec["surface"].cpu().numpy(); sss_parts[d, k] = rec["sss_parts"].cpu().numpy()
            flux[d, k] = fluxes[0, :2, CELL].double().cpu().numpy()
            aice[d, k] = float(inputs["aice"].reshape(-1)[CELL]) if inputs["aice"].numel() == len(c.ocean_index) else np.nan
        if d % 30 == 0 or abs(zdiss[d, -1, 0]) > 50:
            print(f"day {first + d}: heat z {zdiss[d, -1, 0]:+.1f} salt z {zdiss[d, -1, 1]:+.1f} SST {surface[d, -1, 0]:+.2f} "
                  f"SSS {surface[d, -1, 1]:.2f} flux {flux[d].mean(0)[0]:+.0f} W/m2", flush=True)
        if not np.isfinite(zdiss[d, -1]).all() or np.abs(zdiss[d, -1]).max() > nat.STATE_LIMIT:
            days = d + 1
            break
    # ACCESS-OM2 at the cell: daily means and the coupled fluxes
    truth = []
    for y in (1981, 1982):
        yd = torch.load(nat.NATIVE_CACHE / f"year_{y}.pt", weights_only=False, mmap=True)
        n = yd["daily"].shape[0]
        truth.append(np.concatenate([yd["daily"][:, :, CELL].double().numpy(),
                                     yd["coupled"][:, :2, CELL].double().reshape(n, nat.STEPS_PER_DAY, 2).mean(1).numpy()], 1))
    np.savez(OUT, terms=terms[:days], term_names=TERMS, surface=surface[:days], flux=flux[:days], aice=aice[:days],
             zcol=zcol[:days], zdiss=zdiss[:days], sss_parts=sss_parts[:days], first=first, cell=CELL, truth=np.concatenate(truth), truth_first=first)
    print("saved", days, "days", flush=True)


if __name__ == "__main__":
    main()
