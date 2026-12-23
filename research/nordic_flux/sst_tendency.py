"""Teacher-forced SST tendency of pilot 4's networks (750 and 900 updates): every step from ACCESS-OM2's own state (its
last two steps and 60 daily means), one step predicted; the SST after the step against ACCESS-OM2's. Is the network's
SST change biased cold where the ocean loses heat strongly (the Nordic Seas, north of Iceland), even from the true state?
1981, 91 days through the year (days 1, 5, ... 361), all 16 steps of each; network in float16 autocast (as the runs).
Biases in degC per day (one-step bias x 16). Saved: per-cell mean bias maps (sst_tendency.pt)."""
import sys, torch, numpy as np, xarray as xr
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
from Experiment import native_pool as pool
dev = torch.device("cuda", 0)
grid, normalisation, coupler, step, _, _, _ = pool.build(dev)
c = coupler; step.eval()
cells = np.asarray(grid.ocean_cells)
with xr.open_dataset(pool.GRID_PATH) as g:
    glat = g["geolat_t"].values.ravel()[cells]; glon = (g["geolon_t"].values.ravel()[cells] + 180) % 360 - 180
A = torch.from_numpy(grid.area).double().to(dev)
lat, lon = torch.from_numpy(glat).to(dev), torch.from_numpy(glon).to(dev)
nordic = (lat > 66) & (lat <= 80) & (lon > -30) & (lon < 60)
regions = {"global": torch.ones_like(lat, dtype=torch.bool),
           "Nordic/Barents": nordic,
           "  north of Iceland 66-69N 25-15W": (lat > 66) & (lat <= 69) & (lon > -25) & (lon < -15),
           "  Norwegian Sea 66-72N 10W-15E": nordic & (lat <= 72) & (lon >= -10) & (lon < 15),
           "  W Spitsbergen/N Norway 70-80N 0-20E": nordic & (lat > 70) & (lon >= 0) & (lon < 20),
           "  Barents Sea 66-80N 20-60E": nordic & (lon >= 20),
           "Labrador/Irminger 50-66N 65-30W": (lat > 50) & (lat <= 66) & (lon > -65) & (lon < -30),
           "Kuroshio/Gulf Stream 30-45N": (lat > 30) & (lat <= 45) & (((lon > -80) & (lon < -40)) | ((lon > 120) & (lon < 160))),
           "Southern Ocean 45-65S": (lat < -45) & (lat >= -65)}
yf = torch.load(nat.NATIVE_CACHE / "year_1981.pt", weights_only=False, mmap=True)
y0 = nat.year_start_step(1981); day0 = y0 // nat.STEPS_PER_DAY
data = pool.TrainData([1980, 1981], grid, normalisation, dev)
loader = pool.DayLoader(data, pool.GridTables(grid, dev), dev)
days_all = day0 + torch.arange(1, 362, 4)
FLUX_BINS = [-1e9, -300, -200, -100, -50, 0, 1e9]                      # ACCESS-OM2's heat flux of the step, W/m2
months = ((np.datetime64("1981-01-01") + (days_all - day0).numpy().astype("timedelta64[D]")).astype("datetime64[M]").astype(int) % 12)
out = {}
for name in ("updates00750", "updates00900"):
    step.network.load_state_dict(torch.load(f"/scratch/pawsey0364/txs156/OM2-emulator/native/pilot4_run/networks/{name}.pt", map_location=dev, weights_only=True))
    bias = torch.zeros(4, len(cells), dtype=torch.float64, device=dev)      # SST, SSS, u, v one-step error sums
    sq = torch.zeros(4, len(cells), dtype=torch.float64, device=dev)
    by_month = torch.zeros(12, len(regions), dtype=torch.float64, device=dev); n_month = torch.zeros(12, device=dev, dtype=torch.float64)
    fb_sum = torch.zeros(len(FLUX_BINS) - 1, dtype=torch.float64, device=dev); fb_w = torch.zeros_like(fb_sum)
    fbn_sum = torch.zeros_like(fb_sum); fbn_w = torch.zeros_like(fb_sum)
    n = 0
    for chunk, mo_chunk in zip(days_all.split(8), np.split(months, np.arange(8, len(months), 8))):
        loader.request(chunk); day_inputs = loader.get()
        ring = torch.stack([data.day_z(int(d) - nat.MEMORY_DAYS + torch.arange(nat.MEMORY_DAYS)) for d in chunk.tolist()])
        blocks = ring.unflatten(1, (2, nat.MEMORY_BLOCK_DAYS)).mean(2)
        for k in range(nat.STEPS_PER_DAY):
            inputs = pool.step_inputs(day_inputs, k)
            gs = chunk * nat.STEPS_PER_DAY + k
            idx = (gs - y0).tolist()
            x = torch.stack([yf["state"][[i - 2, i - 1, i]] for i in idx]).to(dev).double()
            mean, std = normalisation.state(torch.stack([gs - 2, gs - 1]).T.flatten().to(dev))
            z = ((x[:, :2].flatten(0, 1) - mean) / std).float().view(len(chunk), 12, -1)
            last2 = c.to_grid(z)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                forcing, fluxes = c(last2[:, -6:], inputs)
                prior = torch.cat([c.to_grid(blocks[:, 0]), c.to_grid(blocks[:, 1]), last2], dim=1)
                out_z = step(prior, forcing, gs.to(dev), fluxes[:, nat.COLUMN_FLUXES])
            m1, s1 = normalisation.state(gs.to(dev))
            pred = c.at_ocean(out_z.double()) * s1 + m1                       # (B, 6, N) physical after the step
            err = (pred[:, 2:6] - x[:, 2, 2:6])                                # one-step error of SST, SSS, u, v
            bias += err.sum(0); sq += (err ** 2).sum(0); n += len(chunk)
            e_sst = err[:, 0] * nat.STEPS_PER_DAY                              # degC / day
            for r, (rn, sel) in enumerate(regions.items()):
                v = (e_sst[:, sel] * A[sel]).sum(-1) / A[sel].sum()
                for b, mo in enumerate(mo_chunk):
                    by_month[mo, r] += v[b]
            for mo in mo_chunk:
                n_month[mo] += 1
            F = fluxes[:, 0].double()                                          # the coupled heat flux on the true state (= MOM's)
            for b in range(len(FLUX_BINS) - 1):
                sel = (F >= FLUX_BINS[b]) & (F < FLUX_BINS[b + 1])
                w = A[None, :].expand_as(F) * sel
                fb_sum[b] += (e_sst * w).sum(); fb_w[b] += w.sum()
                wn = w * nordic[None]
                fbn_sum[b] += (e_sst * wn).sum(); fbn_w[b] += wn.sum()
    bias /= n; rms = (sq / n).sqrt()
    print(f"\n################ pilot 4 {name}: {n} teacher-forced steps, 1981", flush=True)
    print("  SST one-step bias (degC/day, area mean) and rms one-step error (degC/day, area rms), by region:")
    for r, (rn, sel) in enumerate(regions.items()):
        b = float((bias[0, sel] * A[sel]).sum() / A[sel].sum()) * 16
        e = float(((rms[0, sel] ** 2 * A[sel]).sum() / A[sel].sum()).sqrt()) * 16
        print(f"    {rn:40s} bias {b:+.4f}  rms {e:.4f}  | by month " + " ".join(f"{float(by_month[m, r] / n_month[m]):+.3f}" if n_month[m] else "  -  " for m in range(12)))
    print("  SST one-step bias (degC/day) by ACCESS-OM2's heat flux into the ocean (W/m2) of the step:   global | Nordic/Barents")
    for b in range(len(FLUX_BINS) - 1):
        print(f"    [{FLUX_BINS[b]:6.0f}, {FLUX_BINS[b + 1]:6.0f}): {float(fb_sum[b] / fb_w[b]):+.4f}  ({float(fb_w[b] / fb_w.sum()):.1%} of area-steps)"
              f"  |  {float(fbn_sum[b] / fbn_w[b]) if fbn_w[b] > 0 else float('nan'):+.4f}  ({float(fbn_w[b] / fbn_w.sum()):.1%})")
    sel = nordic
    worst = torch.argsort(bias[0] * sel)[:10]
    print("  coldest one-step SST bias, Nordic/Barents cells (lat,lon: degC/day): " + "  ".join(f"{glat[i]:.0f},{glon[i]:.0f}: {float(bias[0, i]) * 16:+.3f}" for i in worst.tolist()))
    out[name] = {"bias": bias.cpu(), "rms": rms.cpu()}
torch.save({"maps": out, "glat": glat, "glon": glon}, "/scratch/pawsey0364/txs156/OM2-emulator/research/nordic_flux/sst_tendency.pt")
print("\nsaved", flush=True)
