"""The prescribed leftovers with the open-water formulae's wind along the grid (v6, 2026-12-17). What the joint step adds is linear in the bulk
fluxes B, so rest_new = rest_old + (1 - a)(B_old - B_new): the stress through CICE -> MOM's operator, heat and freshwater at the cells themselves.
-> native/ugrid/rest_v6_YYYY.pt {"rest_tau" (S, 2, N), "cells" (n), "change" (S, 2, n)}.   python prep_rest.py YEAR"""
import sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src"); sys.path.insert(0, "/scratch/pawsey0364/txs156/OM2-emulator/research/joint")
from Experiment import native as nat, native_pool as npl
import stress_grid_u
ROOT = Path("/scratch/pawsey0364/txs156/OM2-emulator"); npl.WEATHER_PATH = ROOT / "cache" / "coupler_weather_all_v1.pt"


@torch.no_grad()
def main(year):
    t0 = time.time(); out_path = ROOT / "native" / "ugrid" / f"rest_v6_{year}.pt"
    grid = nat.Grid(npl.MONTHLY_PATH, npl.WEATHER_PATH, npl.RESTORE_TARGET_PATH); cells = grid.ocean_cells; row = torch.as_tensor(cells // 360)
    import netCDF4 as nc
    with nc.Dataset(ROOT / "rerun_step" / "output000" / "ice" / "OUTPUT" / "iceh_inst.1970-01.nc") as d:
        same, tou = stress_grid_u.cice_ops_u(cells, grid.mask, np.asarray(d["tarea"][:], float), np.asarray(d["uarea"][:], float))
    apply = lambda m, x: torch.sparse.mm(m, x.reshape(-1, x.shape[-1]).T.float()).T.reshape(x.shape)
    g = torch.load(Path(__file__).parent / "vbound" / "grid_angle.pt", weights_only=False); assert (g["cells"].numpy() == np.asarray(cells)).all()
    cs, sn = torch.cos(g["angle"]).float(), torch.sin(g["angle"]).float(); turned = torch.nonzero(g["angle"].abs() > 1e-3).flatten()
    old = torch.load(ROOT / "native" / "ugrid" / f"rest_tau_u_{year}.pt", weights_only=False)["rest_tau"]
    oc = torch.load(ROOT / "native" / f"year_{year}.pt", weights_only=False, mmap=True); prv = ROOT / "native" / f"year_{year - 1}.pt"
    before2 = torch.load(prv, weights_only=False, mmap=True)["state"][-2] if prv.exists() else oc["start"]
    state, start, first = oc["state"], oc["start"], int(oc["first_step"]); S = state.shape[0]
    tau, change, stat = torch.empty_like(old), torch.empty(S, 2, len(turned)), torch.zeros(3, 4, dtype=torch.float64)
    rows = [(row >= 280), (row >= 230) & (row < 280), (row < 200)]
    for k0 in range(0, S, 256):
        k1 = min(k0 + 256, S); s = torch.arange(k0, k1); a = oc["aice"][k0:k1].float()
        end2 = torch.cat([before2[None], start[None], state[:k1 - 2]]) if k0 == 0 else state[k0 - 2:k1 - 2]
        rec = nat.step_records(grid.weather, grid.month_starts, (s - 1 + first).clamp(min=0)).float(); x = end2[:, nat.SURFACE_FOR_COUPLER].float()
        surface = torch.stack([x[:, 0] + 273.15, x[:, 1], x[:, 2]], 1)
        turn = torch.cat([rec[:, :2], torch.stack([rec[:, 2] * cs + rec[:, 3] * sn, rec[:, 3] * cs - rec[:, 2] * sn], 1), rec[:, 4:]], 1)
        diff = nat.native_open_ocean_fluxes(rec, 1 - a, surface) - nat.native_open_ocean_fluxes(turn, 1 - a, surface)
        even = ((s + first) % 2 == 0).view(-1, 1, 1); dt = diff[:, 2:4]
        tau[k0:k1] = old[k0:k1] + torch.where(even, apply(tou, dt), apply(same, dt)); change[k0:k1] = diff[:, :2, turned]
        for q, r in enumerate(rows):
            stat[q] += torch.stack([old[k0:k1][:, :, r].double().square().mean(), tau[k0:k1][:, :, r].double().square().mean(), diff[:, 0, r].double().square().mean(), torch.tensor(1.0, dtype=torch.float64)])
    assert torch.isfinite(tau).all() and torch.isfinite(change).all()
    torch.save({"rest_tau": tau, "cells": turned, "change": change}, str(out_path) + ".tmp"); Path(str(out_path) + ".tmp").rename(out_path)
    r = (stat[:, :3] / stat[:, 3:]).sqrt()
    print(f"REST {year}: {S} steps, {len(turned)} of {len(cells)} cells turned; leftover stress rms (N/m2) before -> after: " + "; ".join(f"{n} {x[0]:.4f} -> {x[1]:.4f}, heat change {x[2]:.2f} W/m2" for n, x in zip(("rows 280+", "230-279", "below 200"), r.tolist())) + f"; {time.time() - t0:.0f} s", flush=True)


main(int(sys.argv[1]))
