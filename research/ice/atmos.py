"""
JRA55-do -> atm_YYYY.pt: every 3-hourly record of the 9 fields CICE gets from libaccessom2, remapped as libaccessom2
does (namcouple: patch weights for tas, huss, uas, vas, psl; first-order conservative for rsds, rlds, prra, prsn;
rmp_jra55_cice_*.nc from common_1deg_jra55), at the ocean cells.
    records (2920 or 2928, 9, N) float16, physical units: tas degC, huss kg/kg x1000 (g/kg), uas, vas m/s, psl hPa from 1013.25,
    rsds, rlds W/m2, prra, prsn kg/m2/s x 86400 (mm/day)
Step k of a day uses the day's record k // 2 (libaccessom2 holds each record over the two 1.5-h steps it covers).

    python atmos.py YEAR
"""
import sys
from pathlib import Path

import numpy as np
import netCDF4 as nc
import scipy.sparse as sp
import torch
import xarray as xr

ROOT = Path("/scratch/pawsey0364/txs156/OM2-emulator")
D = ROOT / "data" / "jra_flux"
FIELDS = [("tas", "01010000", "12312100", 273.15, 1.0), ("huss", "01010000", "12312100", 0.0, 1000.0),
          ("uas", "01010000", "12312100", 0.0, 1.0), ("vas", "01010000", "12312100", 0.0, 1.0),
          ("psl", "01010000", "12312100", 101325.0, 0.01), ("rsds", "01010130", "12312230", 0.0, 1.0),
          ("rlds", "01010130", "12312230", 0.0, 1.0), ("prra", "01010130", "12312230", 0.0, 86400.0),
          ("prsn", "01010130", "12312230", 0.0, 86400.0)]


def main(year):
    mask = np.isfinite(xr.open_dataset(ROOT / "data" / "1deg_ocean_heat_emulator_data_v5.nc")["total_surface_heat_flx"].isel(time=0).values)
    cells = np.flatnonzero(mask.ravel())
    mats = {}
    for kind in ("patch", "1st_conserve"):
        with nc.Dataset(D / f"rmp_jra55_cice_{kind}.nc") as w:
            src = np.asarray(w["src_address"][:]) - 1
            dst = np.asarray(w["dst_address"][:]) - 1
            wt = np.asarray(w["remap_matrix"][:])[:, 0]
            n_src, n_dst = int(w.dimensions["src_grid_size"].size), int(w.dimensions["dst_grid_size"].size)
        mats[kind] = sp.csr_matrix((wt, (dst, src)), shape=(n_dst, n_src))[cells]
        print(f"{kind}: {len(wt)} links, src {n_src}, dst {n_dst}; row sums at ocean cells "
              f"{mats[kind].sum(1).min():.4f} .. {mats[kind].sum(1).max():.4f}", flush=True)
    out = []
    for name, a, b, offset, factor in FIELDS:
        with nc.Dataset(D / f"{name}_input4MIPs_atmosphericState_OMIP_MRI-JRA55-do-1-4-0_gr_{year}{a}-{year}{b}.nc") as ds:
            x = np.asarray(ds[name][:], dtype=np.float32).reshape(ds[name].shape[0], -1)
        M = mats["patch" if name in ("tas", "huss", "uas", "vas", "psl") else "1st_conserve"]
        assert x.shape[1] == M.shape[1], (name, x.shape)
        y = (M @ x.T).T.astype(np.float32)
        out.append((y - offset) * factor)
        print(f"{name}: {x.shape[0]} records, mean {out[-1].mean():.3f}", flush=True)
    n = min(len(o) for o in out)
    assert all(len(o) == n for o in out), [len(o) for o in out]
    torch.save({"records": torch.from_numpy(np.stack(out, 1)).half(), "names": [f[0] for f in FIELDS]},
               ROOT / "ice" / f"atm_{year}.pt")
    print("done", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
