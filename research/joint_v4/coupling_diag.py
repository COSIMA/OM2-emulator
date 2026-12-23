"""
Coupling diagnostics over the test years (2005-2018), free of the emulators' state errors.

MODE=residual (CPU)   The coupler, run on ACCESS-OM2's own states, gives exactly the flux MOM applied: prep.py defines
                      the replayed remainder rest_noice as that flux less what the coupler computes (bulk formulae,
                      open-water radiation and precipitation, CICE's to-ocean fluxes, frazil, restoring). So what the
                      coupler does not capture is rest_noice: runoff (rightly replayed) plus the coupler's shortfall
                      (the merge residual, the bulk formulae's timing). Per cell, per flux (heat, freshwater, tau_x,
                      tau_y, salt), per calendar month: the sums of rest_noice, its square, MOM's applied flux and its
                      square -> ice/diag_coupler_residual.pt
MODE=iceflux (GPU)    The ice network one step at a time from CICE's own state (its ice at the end of the two steps
                      before, the step's JRA55-do record, what CICE got from MOM that step): its to-ocean fluxes against
                      CICE's of the step. Per cell, per flux (fresh, fsalt, fhocn, fswthru, strocnx, strocny), per
                      calendar month: the sums of the prediction, CICE's flux, its square, and the squared error
                      -> RUN/diag_ice_flux.pt (weights: WEIGHTS, a checkpoint with an "ice" entry)
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/scratch/pawsey0364/txs156/OM2-emulator")
ICE = ROOT / "ice"
YEARS = range(int(os.environ.get("FIRST", 2005)), int(os.environ.get("LAST", 2018)) + 1)
SPD = 16


def month_of_steps(year, S):
    days = np.arange(S) // SPD
    dates = np.datetime64(f"{year}-01-01") + days.astype("timedelta64[D]")
    return torch.from_numpy(dates.astype("datetime64[M]").astype(int) % 12)


def residual():
    out = None
    for y in YEARS:
        t0 = time.time()
        j = torch.load(ICE / f"joint_{y}.pt", weights_only=False, mmap=True)["rest_noice"]
        c = torch.load(ROOT / "native" / f"year_{y}.pt", weights_only=False, mmap=True)["coupled"]
        S, F, N = j.shape
        if out is None:
            out = {k: torch.zeros(12, F, N, dtype=torch.float64) for k in ("r", "r2", "c", "c2")}
            out["n"] = torch.zeros(12, dtype=torch.float64)
        mon = month_of_steps(y, S)
        for k0 in range(0, S, 512):
            r, f, m = j[k0:k0 + 512].double(), c[k0:k0 + 512].double(), mon[k0:k0 + 512]
            for name, x in (("r", r), ("r2", r * r), ("c", f), ("c2", f * f)):
                out[name].index_add_(0, m, x)
            out["n"].index_add_(0, m, torch.ones(len(m), dtype=torch.float64))
        print(f"{y}: {time.time() - t0:.0f} s", flush=True)
    out["years"], out["fluxes"] = list(YEARS), ["heat", "freshwater", "tau_x", "tau_y", "salt"]
    torch.save(out, ICE / "diag_coupler_residual.pt")
    n = out["n"].sum()
    for i, name in enumerate(out["fluxes"]):
        rms_r = (out["r2"][:, i].sum(0) / n).mean().sqrt()
        rms_c = (out["c2"][:, i].sum(0) / n).mean().sqrt()
        print(f"{name}: rms replayed remainder {rms_r:.4g}, rms applied flux {rms_c:.4g} ({rms_r / rms_c:.1%})", flush=True)


@torch.no_grad()
def iceflux():
    sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
    sys.path.insert(0, str(ROOT / "research" / "ice"))
    from Experiment import native as nat, native_pool as npl
    import pilot as icep
    device = torch.device("cuda", 0)
    grid = nat.Grid(npl.MONTHLY_PATH, npl.WEATHER_PATH, npl.RESTORE_TARGET_PATH)
    lat = torch.from_numpy(np.broadcast_to(grid.latitude[:, None], grid.mask.shape).ravel()[grid.ocean_cells].copy()).float()
    ice = icep.IceStep(grid.mask, torch.from_numpy(grid.ocean_cells).long(), torch.from_numpy(grid.area).float(), lat,
                       torch.load(ICE / "stats_1970.pt")).to(device)
    ice.unet = ice.unet.to(memory_format=torch.channels_last)
    weights = Path(os.environ["WEIGHTS"])
    ice.unet.load_state_dict(torch.load(weights, map_location=device, weights_only=False)["ice"])
    ice.eval()
    out = None
    for y in YEARS:
        t0 = time.time()
        d = torch.load(ICE / f"ice_year_{y}.pt", weights_only=False)            # whole: its arrays are cell-major
        state, to_ocean = d["state"].contiguous(), d["to_ocean"].contiguous()
        ocean = torch.cat([d["from_ocean"], d["slope"]], 1).contiguous()
        del d
        atm = torch.load(ICE / f"atm_{y}.pt", weights_only=False, mmap=True)["records"]
        S, N = state.shape[0], state.shape[-1]
        if out is None:
            out = {k: torch.zeros(12, 6, N, dtype=torch.float64, device=device) for k in ("pred", "cice", "cice2", "err2")}
            out["n"] = torch.zeros(12, dtype=torch.float64, device=device)
        mon = month_of_steps(y, S).to(device)
        print(f"{y}: loaded in {time.time() - t0:.0f} s", flush=True)
        for k0 in range(2, S, 32):
            s = torch.arange(k0, min(k0 + 32, S))
            prev, cur = state[s - 2].to(device), state[s - 1].to(device)
            a = atm[s // 2].float().to(device)
            o = ocean[s].to(device)
            _, flux, _ = ice(prev, cur, a, o, s.to(device))
            truth = to_ocean[s].to(device).float()
            m = mon[s.to(device)]
            out["pred"].index_add_(0, m, flux.double())
            out["cice"].index_add_(0, m, truth.double())
            out["cice2"].index_add_(0, m, truth.double() ** 2)
            out["err2"].index_add_(0, m, (flux - truth).double() ** 2)
            out["n"].index_add_(0, m, torch.ones(len(s), dtype=torch.float64, device=device))
        print(f"{y}: done in {time.time() - t0:.0f} s", flush=True)
        del state, to_ocean, ocean
    res = {k: v.cpu() for k, v in out.items()}
    res.update(years=list(YEARS), fluxes=["fresh", "fsalt", "fhocn", "fswthru", "strocnx", "strocny"], weights=str(weights))
    torch.save(res, weights.parent / "diag_ice_flux.pt")
    n = res["n"].sum()
    for i, name in enumerate(res["fluxes"]):
        rmse = (res["err2"][:, i].sum(0) / n).mean().sqrt()
        rms = (res["cice2"][:, i].sum(0) / n).mean().sqrt()
        print(f"{name}: one-step rms error {rmse:.4g}, rms of CICE's flux {rms:.4g} ({rmse / rms:.1%})", flush=True)


if __name__ == "__main__":
    (iceflux if os.environ.get("MODE") == "iceflux" else residual)()
