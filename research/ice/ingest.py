"""
CICE per-step rerun (rerun_step/outputNNN, 3-month segments) -> ice_year_YYYY.pt, at the ocean emulator's ocean cells.

Conventions (research/ice/budget.py on January 1970):
  CICE record k   the ice at the END of step k, and the tendencies / fluxes OF step k
                  (V[k] - V[k-1] = (dvidtt + dvidtd)[k] dt to 4e-6; same for the area)
  to the ocean    what CICE sends in step k, MOM applies in step k+1 (sfc_salt_flux_ice[k+1] == fsalt_ai[k])
  from the ocean  CICE's sst, sss, uocn, vocn, frzmlt at record k are what it received in step k (MOM's state at the
                  end of step k-1). The SSH slope is not in CICE's output: taken from MOM's eta_t snapshot of the same
                  time (the snapshot file's record k holds the state at the START of step k, native.py).
Units: volumes m (per unit cell area), area fraction, tendencies per step (m or fraction), fluxes as CICE saves them
(fresh_ai kg/m2/s from cm/day, fsalt_ai kg/m2/s, fhocn_ai / fswthru_ai W/m2, stresses N/m2), velocities on the t-cells.

    python ingest.py YEAR
"""
import sys
import time
from pathlib import Path

import numpy as np
import netCDF4 as nc
import torch

ROOT = Path("/scratch/pawsey0364/txs156/OM2-emulator")
RERUN = ROOT / "rerun_step"
OUT = ROOT / "ice"
MONTHLY = ROOT / "data" / "1deg_ocean_heat_emulator_data_v5.nc"
DT = 5400.0
CMDAY = 0.01 / 86400.0          # cm/day -> m/s
RHO_FW = 1000.0

STATE = [("aicen_1", c) for c in range(5)] + [("vicen_1", c) for c in range(5)] + [("vsnon_1", c) for c in range(5)] \
        + [("Tsfc_1", None), ("uvel_1", None), ("vvel_1", None)]
TEND = ["dvidtt_1", "dvidtd_1", "daidtt_1", "daidtd_1"]                     # cm/day, cm/day, %/day, %/day
TO_OCEAN = ["fresh_ai_1", "fsalt_ai_1", "fhocn_ai_1", "fswthru_ai_1", "strocnx_1", "strocny_1"]
FROM_OCEAN = ["sst_1", "sss_1", "uocn_1", "vocn_1", "frzmlt_1"]
THERMO = ["congel_1", "frazil_1", "snoice_1", "meltt_1", "meltb_1", "meltl_1", "melts_1"]   # cm/day
ON_U = {"uvel_1", "vvel_1", "uocn_1", "vocn_1", "strocnx_1", "strocny_1"}


def u_to_t(field):
    ne = field
    nw = np.roll(field, 1, axis=-1)
    south = lambda x: np.concatenate([np.full_like(x[..., :1, :], np.nan), x[..., :-1, :]], axis=-2)
    corners = np.stack([ne, nw, south(ne), south(nw)])
    count = np.isfinite(corners).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, np.nansum(corners, axis=0) / np.maximum(count, 1), np.nan).astype(field.dtype)


def segments(year):
    return [RERUN / f"output{4 * (year - 1970) + q:03d}" for q in range(4)]


def read(ds, name, cat, cells):
    v = ds[name]
    v.set_auto_mask(False)
    x = np.asarray(v[:] if cat is None else v[:, cat]).astype(np.float32)
    fill = getattr(v, "_FillValue", getattr(v, "missing_value", None))
    if fill is not None:
        x[x == np.float32(fill)] = np.nan
    x[np.abs(x) > 1e19] = np.nan
    if name in ON_U:
        x = u_to_t(x)
    return x.reshape(len(x), -1)[:, cells]


def main(year):
    import xarray as xr
    t0 = time.time()
    mask = np.isfinite(xr.open_dataset(MONTHLY)["total_surface_heat_flx"].isel(time=0).values)
    cells = np.flatnonzero(mask.ravel())
    out = {k: [] for k in ("state", "tend", "to_ocean", "from_ocean", "thermo", "slope")}
    grid = None
    for seg in segments(year):
        if not (seg / ".verified").exists():
            raise FileNotFoundError(f"{seg} not verified yet")
        f = sorted((seg / "ice" / "OUTPUT").glob("iceh_inst.*.nc"))
        f = [p for p in f if p.name.endswith(".nc") and ".tmp" not in p.name]
        assert len(f) == 1, f
        with nc.Dataset(f[0]) as ds:
            if grid is None:
                grid = {k: np.asarray(ds[k][:]) for k in ("dxt", "dyt", "tarea", "tmask", "TLAT")}
                icemask = grid["tmask"].ravel()[cells] > 0.5
                print(f"ocean cells {len(cells)}, of them CICE ocean {icemask.sum()}", flush=True)
            out["state"].append(np.stack([read(ds, n, c, cells) for n, c in STATE], 1))
            scale = {"dvidtt_1": CMDAY * DT, "dvidtd_1": CMDAY * DT, "daidtt_1": 0.01 / 86400 * DT, "daidtd_1": 0.01 / 86400 * DT}
            out["tend"].append(np.stack([read(ds, n, None, cells) * scale[n] for n in TEND], 1))
            out["to_ocean"].append(np.stack([read(ds, n, None, cells) * (CMDAY * RHO_FW if n == "fresh_ai_1" else 1.0)
                                             for n in TO_OCEAN], 1))
            out["from_ocean"].append(np.stack([read(ds, n, None, cells) for n in FROM_OCEAN], 1))
            out["thermo"].append(np.stack([read(ds, n, None, cells) * CMDAY * DT for n in THERMO], 1))
        eta = []
        for snap in sorted((seg / "ocean").glob("ocean_step_snap__*.nc")):
            with nc.Dataset(snap) as ds:
                ds.set_auto_mask(False)
                eta.append(np.asarray(ds["eta_t"][:]).astype(np.float32))
        eta = np.concatenate(eta)
        eta[np.abs(eta) > 1e19] = np.nan
        dx, dy = grid["dxt"], grid["dyt"]
        sx = (np.roll(eta, -1, -1) - np.roll(eta, 1, -1)) / (2 * dx)
        sy = np.full_like(eta, np.nan)
        sy[:, 1:-1] = (eta[:, 2:] - eta[:, :-2]) / (2 * dy[1:-1])
        out["slope"].append(np.nan_to_num(np.stack([sx, sy], 1).reshape(len(eta), 2, -1)[:, :, cells]))
        print(f"{seg.name}: {out['state'][-1].shape[0]} ice records, {len(eta)} ssh records, {time.time() - t0:.0f} s", flush=True)
    res = {}
    for k in list(out):                       # one array at a time: the lists and all their concatenations never coexist
        res[k] = torch.from_numpy(np.concatenate(out.pop(k)))
    S = res["state"].shape[0]
    assert all(v.shape[0] == S for v in res.values()), {k: v.shape for k, v in res.items()}
    for k in ("state", "tend", "to_ocean", "from_ocean", "thermo"):
        bad = ~torch.isfinite(res[k][:, :, torch.from_numpy(icemask)])
        if bad.any():
            print(f"WARNING {k}: {bad.sum().item()} non-finite at ice-model ocean cells; set to 0", flush=True)
        res[k].nan_to_num_()
    # checks: the exact per-step budgets the emulator will be built on
    a = torch.from_numpy(grid["tarea"].ravel()[cells]).double()
    V = res["state"][:, 5:10].double().sum(1)
    A = res["state"][:, 0:5].double().sum(1)
    dV, tV = V[1:] - V[:-1], (res["tend"][1:, 0] + res["tend"][1:, 1]).double()
    dA, tA = A[1:] - A[:-1], (res["tend"][1:, 2] + res["tend"][1:, 3]).double()
    rel = lambda x, y: ((x - y).pow(2).mean().sqrt() / y.pow(2).mean().sqrt()).item()
    print(f"volume budget rms resid / rms {rel(dV, tV):.2e}; area {rel(dA, tA):.2e}", flush=True)
    dyn = (res["tend"][:, 1].double() * a).sum(1)
    thermo = (res["tend"][:, 0].double() * a).sum(1)
    print(f"global dynamic volume change / thermodynamic: rms {dyn.pow(2).mean().sqrt() / thermo.pow(2).mean().sqrt():.2e}", flush=True)
    print(f"max total ice area {A.max():.4f}, min category area {res['state'][:, :5].min():.2e}, "
          f"min volume {res['state'][:, 5:15].min():.2e}", flush=True)
    res.update(cells=torch.from_numpy(cells), icemask=torch.from_numpy(icemask), area=a.float(), first_record_is_end_of_step=0,
               names={"state": [f"{n}{'' if c is None else c}" for n, c in STATE], "tend": TEND, "to_ocean": TO_OCEAN,
                      "from_ocean": FROM_OCEAN, "thermo": THERMO, "slope": ["deta_dx", "deta_dy"]})
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(res, OUT / f"ice_year_{year}.pt.tmp")
    (OUT / f"ice_year_{year}.pt.tmp").rename(OUT / f"ice_year_{year}.pt")
    print(f"{year}: {S} steps written, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
