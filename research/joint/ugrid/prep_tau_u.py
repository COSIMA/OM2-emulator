"""The residual stress on MOM's corners (UGRID_TAU, 2026-12-16): rest_U = MOM's tau on its u-cells (rerun, every step,
not averaged onto the t-cells) - the CICE -> MOM operator (stress_grid_u, by the step's parity) of the merged t-cell
stress CICE sent (prep3.py's `merged`: (1 - a) B_cice - a strocnT of step s-1). The joint step adds the same operator of
its own merged stress: on ACCESS-OM2's state, exactly MOM's tau. -> native/ugrid/rest_tau_u_YYYY.pt {"rest_tau" (S, 2, N)}
Check: u_to_t of MOM's corner tau is year_YYYY.pt's coupled tau.      python prep_tau_u.py YEAR"""
import sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
sys.path.insert(0, "/scratch/pawsey0364/txs156/OM2-emulator/research/joint")
from Experiment import native as nat, native_pool as npl
import stress_grid_u, prep3

ROOT = Path("/scratch/pawsey0364/txs156/OM2-emulator"); ICE = ROOT / "ice"


def main(year):
    out_path = ROOT / "native" / "ugrid" / f"rest_tau_u_{year}.pt"
    if out_path.exists():
        print("done already"); return
    t0 = time.time()
    grid = nat.Grid(npl.MONTHLY_PATH, npl.WEATHER_PATH, npl.RESTORE_TARGET_PATH)
    import netCDF4 as nc
    with nc.Dataset(ROOT / "rerun_step" / "output000" / "ice" / "OUTPUT" / "iceh_inst.1970-01.nc") as d:
        tarea, uarea = np.asarray(d["tarea"][:], float), np.asarray(d["uarea"][:], float)
    same, tou = stress_grid_u.cice_ops_u(grid.ocean_cells, grid.mask, tarea, uarea)
    apply = lambda m, x: torch.sparse.mm(m, x.reshape(-1, x.shape[-1]).T.float()).T.reshape(x.shape)
    sT = torch.load(ICE / f"strocnT_{year}.pt", weights_only=False)["strocnT"]
    pT = ICE / f"strocnT_{year - 1}.pt"
    sT_prev = torch.load(pT, weights_only=False)["strocnT"][-1].clone() if pT.exists() else sT[0]
    oc = torch.load(ROOT / "native" / f"year_{year}.pt", weights_only=False, mmap=True)
    prv = ROOT / "native" / f"year_{year - 1}.pt"
    before2 = torch.load(prv, weights_only=False, mmap=True)["state"][-2] if prv.exists() else oc["start"]
    state, start, first = oc["state"], oc["start"], int(oc["first_step"])
    S = state.shape[0]
    # MOM's corner tau: the reader without its u -> t average
    for k in ("tau_x", "tau_y"):
        name, kind, _ = nat.RERUN_NAMES[k]; nat.RERUN_NAMES[k] = (name, kind, False)
    folders = [nat.RERUN / str(year)] + ([nat.RERUN / str(year + 1)] if (nat.RERUN / str(year + 1)).exists() else [])
    rerun = nat.RerunYear(year, folders)
    cells = grid.ocean_cells
    out = torch.empty(S, 2, len(cells))
    worst = 0.0
    for k0 in range(0, S, 256):
        k1 = min(k0 + 256, S)
        s = torch.arange(k0, k1)
        a = oc["aice"][k0:k1].double()
        if k0 == 0:
            end2 = torch.cat([before2[None], start[None], state[:k1 - 2]])
        else:
            end2 = state[k0 - 2:k1 - 2]
        b_cice = prep3.bulk(grid, (s - 1 + first).clamp(min=0), end2, a)
        stT = torch.cat([sT_prev[None], sT[:k1 - 1]])[k0:] if k0 == 0 else sT[k0 - 1:k1 - 1]
        merged = (b_cice[:, 2:4] - a[:, None] * stT.double()).float()
        even = ((s + first) % 2 == 0).view(-1, 1, 1)
        opd = torch.where(even, apply(tou, merged), apply(same, merged))
        raw = np.stack([rerun.read(k, list(range(k0, k1))) for k in ("tau_x", "tau_y")], 1)   # (n, 2, H, W)
        if k0 == 0:
            t = nat.u_to_t(raw).reshape(len(raw), 2, -1)[:, :, cells]
            worst = float(np.abs(np.nan_to_num(t) - oc["coupled"][k0:k1, 2:4].numpy()).max())
        tau_u = torch.from_numpy(np.nan_to_num(raw.reshape(len(raw), 2, -1)[:, :, cells])).float()
        out[k0:k1] = tau_u - opd
    torch.save({"rest_tau": out}, str(out_path) + ".tmp")
    Path(str(out_path) + ".tmp").rename(out_path)
    print(f"{year}: {S} steps; u_to_t check {worst:.2e} N/m2; rest rms {out[::97].pow(2).mean().sqrt():.4g}, "
          f"MOM corner tau rms {tau_u.pow(2).mean().sqrt():.4g}; {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
