"""Variability benchmark against ACCESS-OM2. One coupled free run 1970-03 .. 2018-12 from ACCESS-OM2's true states of
Jan and Feb 1970, under the real JRA55-do atmosphere and sea ice, with the notebooks' coupler, constraint and
dissipation (as committed). Compares, cell by cell, the variability of anomalies (from the monthly climatology) with
ACCESS-OM2's over the same months.

    python variability.py UNet 42 1        deterministic network, seed 42
    python variability.py UNet_CRPS 42 10  CRPS network, seed 42, 10 members

Saves research/variability/<name>.npz (maps) and .json (area-weighted summaries)."""
import json, sys, time
from pathlib import Path
import numpy as np

NB, SEED, MEMBERS = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
REPO = Path("/software/projects/pawsey0364/txs156/OM2-emulator")
OUT = Path("/scratch/pawsey0364/txs156/OM2-emulator/research/variability"); OUT.mkdir(exist_ok=True)
import os
os.environ["SEED"] = str(SEED)
cells = ["".join(c["source"]) for c in json.load(open(REPO / "notebooks" / f"Ocean_Emulator_{NB}.ipynb"))["cells"]]
g = {"__name__": "variability"}
for i in (2, 4, 6, 7, 9, 10, 12, 13, 16, 17):
    exec(cells[i], g)
torch, DEVICE, P = g["torch"], g["DEVICE"], g["PROGNOSTIC"]
n = len(P); n_inputs = g["N_PRIOR"] * n + len(g["FORCING"])
crps = NB.endswith("CRPS")
noise = g["NOISE_CHANNELS"] if crps else 0
unet = g["UNet"](input_channel_count=n_inputs + noise, output_channel_count=n, width_multiplier=g["WIDTH_MULTIPLIER"],
                 width_channel_count=n_inputs)
model = g["ForwardEmulator"](unet, n_prognostic=n, noise_channels=noise) if crps else g["ForwardEmulator"](unet, n_prognostic=n)
weights = g["RUN_DIR"] / ("crps_ensemble" if crps else "deterministic") / "weights.pt"
model.load_state_dict(torch.load(weights, map_location="cpu")); model = model.to(DEVICE).eval()
print(f"{NB} seed {SEED}: {weights}, {MEMBERS} member(s), dissipation {g['DISSIPATION']}", flush=True)

mi, months, state_z, state_std = g["month_index"], g["months"], g["state_z"], g["state_std"]
start = mi["1970-02"]; end = mi["2018-12"]
target = torch.arange(start + 1, end + 1)
torch.manual_seed(SEED); torch.cuda.manual_seed(SEED)
t0 = time.time()
with torch.no_grad():
    z, totals = g["coupled_rollout"](model, g["coupler"], prior=state_z[start - 1: start + 1], target_indices=target,
                                     initial_index=start, constraint=g["constraint"], dissipation=g["dissipation"],
                                     initial_flux_totals=g["saved"]["forcing_total"][start], members=MEMBERS)
print(f"free run {months[start + 1]} .. {months[end]}: {len(target)} months in {(time.time() - t0) / 60:.1f} min", flush=True)

std = state_std[target].float()                         # (N, P, H, W)
emu = (z.float() * std).numpy()                         # (M, N, P, H, W) anomalies, physical units
tru = (state_z[target].float() * std).numpy()           # (N, P, H, W)
ocean = g["mask"].numpy() == 1
area = g["area"].numpy() * ocean
lat = np.asarray(g["latitude"]); lat = lat if lat.ndim == 2 else np.broadcast_to(lat[:, None], ocean.shape)
labels = [months[i] for i in target.tolist()]
year = np.array([int(s[:4]) for s in labels])
mon = np.array([int(s[5:]) for s in labels])


def detrend(x, axis):
    """Remove a least-squares line along `axis` (time)."""
    x = np.moveaxis(x, axis, 0); t = np.arange(x.shape[0], dtype=np.float32); t -= t.mean()
    slope = np.tensordot(t, x - x.mean(0), axes=(0, 0)) / (t ** 2).sum()
    return np.moveaxis(x - x.mean(0) - t.reshape(-1, *[1] * (x.ndim - 1)) * slope, 0, axis)


def annual(x, years):       # x (..., N, P, H, W) monthly -> (..., Y, P, H, W) calendar-year means
    return np.stack([x[..., year == y, :, :, :].mean(-4) for y in years], -4)


regions = {"global": ocean, "Southern Ocean (S of 35S)": ocean & (lat < -35), "south (35S-20S)": ocean & (lat >= -35) & (lat < -20),
           "tropics (20S-20N)": ocean & (abs(lat) <= 20), "north (N of 20N)": ocean & (lat > 20)}


def wmean(field, region):   # area-weighted mean over a region of a (P, H, W) field -> (P,)
    w = area * region
    return np.nansum(field * w, axis=(-2, -1)) / w.sum()


out, maps = {"name": f"{NB}_seed{SEED}", "members": MEMBERS, "variables": P}, {}
for period, (y0, y1) in {"1971-2018": (1971, 2018), "2001-2018 (after training)": (2001, 2018)}.items():
    years = list(range(y0, y1 + 1))
    for scale in ("annual", "monthly"):
        if scale == "annual":
            e, t_ = detrend(annual(emu, years), 1), detrend(annual(tru, years), 0)
        else:
            sel = (year >= y0) & (year <= y1)
            e, t_ = detrend(emu[:, sel], 1), detrend(tru[sel], 0)
        var_true = t_.var(0)                              # ACCESS-OM2
        var_member = e.var(1).mean(0)                     # one member's own variability, averaged over members
        mean = e.mean(0)
        var_mean = mean.var(0)                            # the ensemble mean's (forced) variability
        var_resid = (t_ - mean).var(0)                    # what the ensemble mean misses
        var_spread = e.var(0, ddof=1).mean(0) if MEMBERS > 1 else np.zeros_like(var_true)
        cov = ((t_ - t_.mean(0)) * (mean - mean.mean(0))).mean(0)
        corr = cov / np.sqrt(var_true * var_mean + 1e-30)
        key = f"{period}, {scale}"
        if period.startswith("1971"):
            maps.update({f"{scale}_var_true": var_true, f"{scale}_var_member": var_member, f"{scale}_var_mean": var_mean,
                         f"{scale}_var_spread": var_spread, f"{scale}_var_resid": var_resid, f"{scale}_corr": corr})
        out[key] = {r: {
            "std ratio, member / ACCESS-OM2": np.sqrt(wmean(var_member, m) / wmean(var_true, m)).round(3).tolist(),
            "std ratio, ensemble mean / ACCESS-OM2": np.sqrt(wmean(var_mean, m) / wmean(var_true, m)).round(3).tolist(),
            "std ratio, spread / ACCESS-OM2": np.sqrt(wmean(var_spread, m) / wmean(var_true, m)).round(3).tolist(),
            "std ratio, spread / ensemble-mean error": np.sqrt(wmean(var_spread, m) / wmean(var_resid, m)).round(3).tolist(),
            "correlation, ensemble mean vs ACCESS-OM2 (area mean)": wmean(np.nan_to_num(corr), m).round(3).tolist(),
        } for r, m in regions.items()}

# Drift: global area-mean anomaly, by decade, ensemble mean vs ACCESS-OM2.
dec = {}
for d0 in range(1970, 2020, 10):
    sel = (year >= d0) & (year < d0 + 10)
    dec[f"{d0}s"] = {"emulator": wmean(emu[:, sel].mean((0, 1)), ocean).tolist(), "ACCESS-OM2": wmean(tru[sel].mean(0), ocean).tolist()}
out["global-mean anomaly by decade"] = dec
np.savez_compressed(OUT / f"{NB}_seed{SEED}.npz", lat=lat, ocean=ocean, area=area, **{k: v.astype(np.float32) for k, v in maps.items()})
json.dump(out, open(OUT / f"{NB}_seed{SEED}.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if "1971-2018" in k}, indent=1), flush=True)
