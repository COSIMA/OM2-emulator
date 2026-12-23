"""(rebuild copy, 2026-12-23: checked against joint3 instead of ice_year)
CICE's ice velocities at its U-points (corners), every step -> ice/ugrid/icevel_YYYY.pt (2026-12-16).
ice_year_YYYY.pt holds them averaged onto the tracer cells (research/ice/ingest.py u_to_t), which cannot hold a
2-grid-point pattern. Stored as native/ugrid/vel_YYYY.pt is: u(j, i) at the north-east corner of tracer cell (j, i), at
the ocean emulator's cells' indices; dry corners 0.
    state (S, 2, N) float32 uvel, vvel at the end of each step (ice_year's records)
Checked: u_to_t of these is ice_year's state channels 16, 17 (uvel_1, vvel_1).
    python ingest_ice_u.py YEAR"""
import sys, time
import numpy as np, netCDF4 as nc, torch
sys.path.insert(0, "/scratch/pawsey0364/txs156/OM2-emulator/research/ice")
import ingest as I

def main(year):
    out_path = I.ROOT / "ice" / "ugrid" / f"icevel_{year}.pt"
    if out_path.exists():
        print("done already"); return
    t0 = time.time()
    # 2026-12-23: ice_year_YYYY.pt (68 GB a year) was on unreadable /scratch targets; the cells are the grid's (ice_year_1970's),
    # and the check is against joint3_YYYY.pt's ice_last2 (CICE's state at each day's last two steps; research/joint/prep.py)
    cells = torch.load(I.OUT / "ice_year_1970.pt", weights_only=False, mmap=True)["cells"].numpy()
    last2 = torch.load(I.ROOT / "ice" / f"joint3_{year}.pt", weights_only=False, mmap=True)["ice_last2"]
    days = last2.shape[0]; SPD = 16
    ref_steps = {}
    for d in range(days):
        ref_steps[d * SPD + SPD - 2] = last2[d, 16:18].numpy(); ref_steps[d * SPD + SPD - 1] = last2[d, 34:36].numpy()
    parts = []
    for seg in I.segments(year):
        f = [p for p in sorted((seg / "ice" / "OUTPUT").glob("iceh_inst.*.nc")) if ".tmp" not in p.name]
        assert len(f) == 1, f
        with nc.Dataset(f[0]) as ds:
            x = []
            for k in ("uvel_1", "vvel_1"):
                v = ds[k]; v.set_auto_mask(False)
                a = np.asarray(v[:]).astype(np.float32); a[np.abs(a) > 1e19] = np.nan
                x.append(a)
            x = np.stack(x, 1)                                                 # (n, 2, H, W)
        t = I.u_to_t(x).reshape(len(x), 2, -1)[:, :, cells]
        k0 = sum(len(p) for p in parts)
        ks = [k for k in range(k0, k0 + len(x)) if k in ref_steps]
        err = max(np.abs(np.nan_to_num(t[k - k0]) - ref_steps[k]).max() for k in ks)
        assert err < 1e-5, f"{seg.name}: u_to_t differs from joint3's ice_last2 by {err} ({len(ks)} steps checked)"
        parts.append(np.nan_to_num(x.reshape(len(x), 2, -1)[:, :, cells]))
        print(f"{seg.name}: {len(x)} steps, check {err:.1e}, {time.time() - t0:.0f} s", flush=True)
    state = torch.from_numpy(np.concatenate(parts))
    assert state.shape[0] == days * SPD, (state.shape, days * SPD)
    torch.save({"state": state}, str(out_path) + ".tmp")
    (out_path.parent / (out_path.name + ".tmp")).rename(out_path)
    print(f"{year}: {state.shape} written, {time.time() - t0:.0f} s", flush=True)

if __name__ == "__main__":
    main(int(sys.argv[1]))
