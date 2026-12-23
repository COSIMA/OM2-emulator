"""Build a pool with the smoke test's trained network on 1 GCD and map its states, every variable, against ACCESS-OM2."""
import sys, numpy as np, torch, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat, native_pool as npl
dev = torch.device("cuda", 0)
grid, norm, coupler, step, losses, mask, area = npl.build(dev)
saved = torch.load("/scratch/pawsey0364/txs156/OM2-emulator/research/native_pool_smoke/run/checkpoint.pt", map_location=dev, weights_only=False)
step.network.load_state_dict(saved["network"])
print("network from the smoke test, epoch", saved["epoch"], flush=True)
npl.TRAIN_YEARS, npl.VALID_YEAR = (1970, 1975), 1976
data = npl.TrainData(list(range(1970, 1977)), grid, norm, dev)
loader = npl.DayLoader(data, npl.GridTables(grid, dev), dev)
pool = npl.Pool(data, coupler, step, 4, torch.Generator().manual_seed(1))
first = nat.year_start_step(1970) // 16 + nat.MEMORY_DAYS + 1
last = (nat.year_start_step(1975) + nat.steps_in_year(1975)) // 16 - npl.WINDOW_DAYS
pool.build(30, torch.arange(first, last), loader)
print("runs start on days", pool.start_day.tolist(), "valid starts", pool.valid.tolist(), flush=True)
names = ["Heat content", "Salt content", "SST", "SSS", "Surface u", "Surface v"]
monthly = __import__("xarray").open_dataset(npl.MONTHLY_PATH)
lat, lon = monthly["yt_ocean"].values, monthly["xt_ocean"].values
r = 0
ages = [1, 10, 20, 29]
fig, axes = plt.subplots(6, 3 * len(ages) // len(ages) * 0 + 3 * 2, figsize=(26, 22), constrained_layout=True)
cols = [(a, kind) for a in (ages[0], ages[-1]) for kind in ("pool", "ACCESS-OM2", "difference")]
fig, axes = plt.subplots(6, len(cols), figsize=(28, 20), constrained_layout=True)
for v in range(6):
    for c, (a, kind) in enumerate(cols):
        day = int(pool.start_day[r]) + a
        own = pool.daily[r, a, v].float()
        truth = data.day_z(torch.tensor([day]))[0, v]
        x = {"pool": own, "ACCESS-OM2": truth, "difference": own - truth}[kind]
        x = coupler.to_grid(x[None, None].float())[0, 0].cpu().numpy()
        x[~grid.mask] = np.nan
        lim = 3 if kind != "difference" else 1.5
        im = axes[v, c].pcolormesh(lon, lat, x, cmap="RdBu_r", vmin=-lim, vmax=lim, shading="auto")
        axes[v, c].set_xticks([]); axes[v, c].set_yticks([])
        axes[v, c].set_title(f"{names[v]} z: {kind}, day {a + 1} of the run", fontsize=9)
        if c % 3 != 0 or True:
            fig.colorbar(im, ax=axes[v, c], shrink=0.8)
date = np.datetime64("1970-01-01") + np.timedelta64(int(pool.start_day[r]), "D")
fig.suptitle(f"A pool run (smoke-test network) from ACCESS-OM2's state on {date}: day 2 and day 30, as z-scores", fontsize=13)
fig.savefig("/scratch/pawsey0364/txs156/OM2-emulator/research/native_pool_smoke/pool_maps.png", dpi=90)
rms = [[float((pool.daily[r, a, v].float() - data.day_z(torch.tensor([int(pool.start_day[r]) + a]))[0, v]).pow(2).mean().sqrt()) for a in range(30)] for v in range(6)]
print("rms z difference from ACCESS-OM2, days 1, 10, 20, 30:", [[round(x[i], 2) for i in (0, 9, 19, 29)] for x in rms], flush=True)
