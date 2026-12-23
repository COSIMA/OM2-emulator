"""Does a network keep its variability? Two measures over a free run's common months (before any member went astray):
  temporal  per cell, the std of monthly anomalies (each source's own monthly climatology and linear trend removed),
            member / ACCESS-OM2, median over cells (per region and variable); median over members
  spread    per cell, the std across members of the monthly means (intrinsic variability: the members differ only
            by 1e-3 z at the start), as a fraction of ACCESS-OM2's temporal std, median over cells; last month and
            the mean over the last 6 months
    python variability.py RUN_DIR [RUN_DIR ...]   (months: from 1981-01 to MONTHS_END)"""
import sys
from pathlib import Path
import numpy as np
import torch

OM2 = Path("/scratch/pawsey0364/txs156/OM2-emulator/native/freerun/accessom2_1981_2005/accessom2.pt")
MONTHS = 34                                   # Jan 1981 - Oct 1983: the drift pilot's members all ran to Dec 1983
NAMES = ["heat", "salt", "SST", "SSS", "u", "v", "Qnet", "FW"]
REGIONS = {"global": (-90, 90), "Arctic >66N": (66, 90), "N 30-66N": (30, 66), "tropics 30S-30N": (-30, 30),
           "Southern <30S": (-90, -30), "Southern <60S": (-90, -60)}


def anomalies(x):
    """x (months, 8, N) -> monthly climatology and linear trend removed."""
    x = x.astype(np.float64)
    m = np.arange(len(x)) % 12
    for k in range(12):
        x[m == k] -= x[m == k].mean(0)
    t = np.arange(len(x)) - (len(x) - 1) / 2
    slope = (t[:, None, None] * x).sum(0) / (t * t).sum()
    return x - t[:, None, None] * slope[None]


def main(dirs):
    om2 = torch.load(OM2, weights_only=False)
    ref = om2["monthly"].numpy().reshape(-1, 8, om2["monthly"].shape[-1])[:MONTHS]
    lat = None
    import xarray as xr
    sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
    from Experiment import native_pool as pool
    with xr.open_dataset(pool.GRID_PATH) as g:
        lat_all = g["geolat_t"].values.ravel()
    ocean = np.flatnonzero(np.isfinite(ref[0, 2])) if lat is None else None
    ref_std = anomalies(ref).std(0)                                       # (8, N)
    for d in dirs:
        files = sorted(Path(d).glob("member_*.pt"))
        mons = []
        for f in files:
            m = torch.load(f, weights_only=False)
            if m["astray_day"] >= 0 and m["astray_day"] - m["first_day"] < MONTHS * 30.4:
                continue
            mons.append(m["monthly"][:MONTHS].numpy())
        mons = np.stack(mons)                                             # (members, months, 8, N)
        N = mons.shape[-1]
        if lat is None:
            # ocean-cell latitudes: the grid's ocean cells in the order the runs use
            g = pool.Grid if False else None
        print(f"\n### {d}: {len(mons)} members x {MONTHS} months; shapes {mons.shape} {ref.shape} {ref_std.shape}")
        ratio = np.stack([anomalies(x).std(0) for x in mons]) / np.maximum(ref_std, 1e-30)   # (members, 8, N)
        spread = mons.std(0) / np.maximum(ref_std, 1e-30)                                     # (months, 8, N)
        yield d, np.median(ratio, 0), spread


if __name__ == "__main__":
    import xarray as xr
    sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
    from Experiment import native as nat
    from Experiment import native_pool as pool
    grid = nat.Grid(pool.MONTHLY_PATH, pool.WEATHER_PATH, pool.RESTORE_TARGET_PATH)
    with xr.open_dataset(pool.GRID_PATH) as g:
        lat = g["geolat_t"].values.ravel()[grid.ocean_cells]
    for d, ratio, spread in main(sys.argv[1:]):
        print("temporal std ratio, member / ACCESS-OM2 (median over cells, then members):")
        print(f"  {'region':16s}" + "".join(f"{n:>7s}" for n in NAMES))
        for r, (lo, hi) in REGIONS.items():
            sel = (lat >= lo) & (lat < hi)
            print(f"  {r:16s}" + "".join(f"{np.nanmedian(ratio[v, sel]):7.2f}" for v in range(8)))
        print("ensemble spread / ACCESS-OM2 temporal std (median over cells): month 6, 12, 24, last 6")
        for v in range(6):
            s = [np.nanmedian(spread[k, v]) for k in (5, 11, 23)] + [np.nanmedian(spread[-6:, v].mean(0))]
            print(f"  {NAMES[v]:5s}" + "".join(f"{x:7.3f}" for x in s))
