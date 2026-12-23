"""(Face-transport step: NETWORK env, default pilot 4's network.pt; T = prescribed - its mean + the network's face
convergence; the columns L_std = the network's convergence, mean_removed = the prescribed part's mean.)
Teacher-forced transport of pilot 2's 900-update network: every step from ACCESS-OM2's own last two steps (and its
60 daily means), one step predicted, the column transport the step applies compared with ACCESS-OM2's,
T_true(s) = X(s) - X(s-1) - 5400 F_MOM(s). The step's transport split as NativeStep builds it: the climatology T_clim,
the network's change L x std, the river-mouth term, the ocean-mean removal. Also the coupler's flux on the true state
against MOM's. Arctic (geographic > 66N) and sub-regions, in TW; 1981 (validation) and 1978 (training); network in
float16 autocast (as the runs) and float32. Maps of the mean errors saved for plots."""
import sys, torch, numpy as np, xarray as xr
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
from Experiment import native_pool as pool
dev = torch.device("cuda", 0)
grid, normalisation, coupler, step, _, _, _ = pool.build(dev)
import os
from pathlib import Path
NETWORK = os.environ.get("NETWORK", "/scratch/pawsey0364/txs156/OM2-emulator/native/pilot4_run/network.pt")
step.network.load_state_dict(torch.load(NETWORK, map_location=dev, weights_only=True))
print("network", NETWORK, flush=True)
step.eval(); c = coupler
cells = np.asarray(grid.ocean_cells)
with xr.open_dataset(pool.GRID_PATH) as g:
    glat = g["geolat_t"].values.ravel()[cells]; glon = (g["geolon_t"].values.ravel()[cells] + 180) % 360 - 180
A = torch.from_numpy(grid.area).double().to(dev)
regions = {"Arctic >66N": glat > 66, "central >80N": glat > 80, "Canadian Archipelago": (glat > 66) & (glat < 84) & (glon > -130) & (glon < -60),
           "Kara/Siberian": (glat > 66) & (glat <= 80) & (glon >= 60), "Beaufort/Chukchi": (glat > 66) & (glat <= 80) & (glon <= -130),
           "Nordic/Barents": (glat > 66) & (glat <= 80) & (glon > -30) & (glon < 60), "global": np.ones_like(glat, bool)}
regions = {k: torch.from_numpy(v).to(dev) for k, v in regions.items()}
S = nat.STEP_SECONDS

def run(year, years, precision):
    data = pool.TrainData(years, grid, normalisation, dev)
    loader = pool.DayLoader(data, pool.GridTables(grid, dev), dev)
    yf = torch.load(nat.NATIVE_CACHE / f"year_{year}.pt", weights_only=False, mmap=True)
    y0 = nat.year_start_step(year)
    day0 = y0 // nat.STEPS_PER_DAY
    days_all = day0 + torch.arange(70, 360, 6)                       # 49 days from March on (60-day memory inside the year files)
    keys = ["T_emu", "T_clim", "L_std", "mouth", "mean_removed", "T_true", "F_cpl", "F_mom"]
    sums = {k: torch.zeros(2, len(cells), dtype=torch.float64, device=dev) for k in keys}
    series = {k: [] for k in ["dT", "dTclim", "dL", "dF"]}
    n = 0
    for days in days_all.split(8):
        loader.request(days)
        day_inputs = loader.get()
        ring = torch.stack([data.day_z(int(d) - nat.MEMORY_DAYS + torch.arange(nat.MEMORY_DAYS)) for d in days.tolist()])
        blocks = ring.unflatten(1, (2, nat.MEMORY_BLOCK_DAYS)).mean(2)
        for k in range(nat.STEPS_PER_DAY):
            inputs = pool.step_inputs(day_inputs, k)
            g = days * nat.STEPS_PER_DAY + k                            # global step predicted
            idx = (g - y0).tolist()
            x = torch.stack([yf["state"][[i - 2, i - 1, i]] for i in idx]).to(dev).double()      # (B, 3, 6, N) physical
            F_mom = torch.stack([yf["coupled"][i] for i in idx]).to(dev).double()[:, nat.COLUMN_FLUXES]
            mean, std = normalisation.state(torch.stack([g - 2, g - 1]).T.flatten().to(dev))
            z = ((x[:, :2].flatten(0, 1) - mean) / std).float().view(len(days), 12, -1)
            last2 = c.to_grid(z)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=precision == "fp16"):
                forcing, fluxes = c(last2[:, -6:], inputs)
                prior = torch.cat([c.to_grid(blocks[:, 0]), c.to_grid(blocks[:, 1]), last2], dim=1)
                latest = prior[:, -6:]
                output = step.network(prior, forcing, c.mask)
            F = fluxes[:, nat.COLUMN_FLUXES].double()
            m, s_ = (q[:, nat.COLUMNS].double() for q in normalisation.state(g.to(dev)))
            mb, sb = (q[:, nat.COLUMNS].double() for q in normalisation.state((g - 1).to(dev)))
            fm = normalisation.flux(g.to(dev))[:, nat.COLUMN_FLUXES].double()
            T_clim = m - mb - S * fm
            mouth = -S * (F - fm) * step.mouth
            pre = T_clim + mouth
            removed = (pre * step.area_weight).sum(-1, keepdim=True).expand_as(pre)
            cell_scale = normalisation.tendency_std[nat.COLUMNS].double()[None, :, None] * s_ * c.cell_area.double()
            L_std = c.at_ocean(step.faces(output[:, nat.COLUMNS], output[:, nat.FACES], c.to_grid(cell_scale))) / c.cell_area.double()
            T_emu = pre - removed + L_std
            xc = x[:, :, nat.COLUMNS]
            T_true = xc[:, 2] - xc[:, 1] - S * F_mom
            vals = {"T_emu": T_emu, "T_clim": T_clim, "L_std": L_std, "mouth": mouth, "mean_removed": -removed, "T_true": T_true,
                    "F_cpl": S * F, "F_mom": S * F_mom}
            for kk, v in vals.items():
                sums[kk] += v.sum(0)
            ar = regions["Arctic >66N"]
            tw = lambda q: float((q[:, 0][:, ar] * A[ar]).sum() / S / len(days) / 1e12)
            series["dT"].append(tw(T_emu - T_true)); series["dTclim"].append(tw(T_clim - T_true)); series["dL"].append(tw(L_std))
            series["dF"].append(tw(S * (F - F_mom)))
            n += len(days)
    mean_ = {k: v / n for k, v in sums.items()}
    print(f"\n=== {year} ({'validation' if year == 1981 else 'training'}), network {precision}: {n} teacher-forced steps", flush=True)
    for col, unit, conv in ((0, "TW", 1e12), (1, "Gkg salt/s x1e-3", 1e9)):
        name = "HEAT" if col == 0 else "SALT"
        print(f"  {name} column, region mean over steps ({unit}): ACCESS T_true | emulator T = T_clim + L*std + mouth - mean  | T error | flux error (coupler on truth - MOM)")
        for r, sel in regions.items():
            f = lambda q: float((q[col, sel] * A[sel]).sum() / S / conv)
            print(f"    {r:22s} {f(mean_['T_true']):+9.2f} | {f(mean_['T_emu']):+9.2f} = {f(mean_['T_clim']):+9.2f} {f(mean_['L_std']):+9.2f} {f(mean_['mouth']):+7.2f} {f(mean_['mean_removed']):+7.2f}"
                  f" | {f(mean_['T_emu'] - mean_['T_true']):+8.2f} | {f(mean_['F_cpl'] - mean_['F_mom']):+8.2f}")
    a = np.array(series["dT"]); b = np.array(series["dTclim"]); l = np.array(series["dL"])
    print(f"  Arctic heat, per batch-step (8 days): T error mean {a.mean():+.1f} TW, std {a.std():.1f}, positive in {np.mean(a > 0):.0%} of steps;"
          f" T_clim alone - T_true {b.mean():+.1f}; network's L*std {l.mean():+.1f}; flux error {np.mean(series['dF']):+.1f}")
    return {k: v.cpu() for k, v in mean_.items()}

out = {}
out["1981_fp16"] = run(1981, [1980, 1981], "fp16")
out["1978_fp16"] = run(1978, [1977, 1978], "fp16")
torch.save({"maps": out, "glat": glat, "glon": glon}, f"/scratch/pawsey0364/txs156/OM2-emulator/research/teacher_forced/maps_face_{Path(NETWORK).parent.parent.name if Path(NETWORK).parent.name == 'networks' else Path(NETWORK).parent.name}_{Path(NETWORK).stem}.pt")
print("\nmaps saved")
