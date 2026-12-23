"""Corner (B-grid U-point) surface velocities for the U-grid emulator (2026-12-16).

The ingest (native.ingest_year) averaged MOM's usurf, vsurf onto the tracer cells (native.u_to_t): that average cannot
hold a 2-grid-point pattern (checkerboard, row or column stripes), so the network never saw one and the free runs
grow them unchecked. The U-grid version keeps the corner values. They are stored at the tracer ocean cells' indices
(the state's N): u(j, i) is MOM's U-point at the north-east corner of tracer cell (j, i); a U-point is wet only where
its four tracer cells are, so every wet U-point's (j, i) is a tracer ocean cell; tracer cells whose own corner is land
hold 0 (umask False).

One year per task -> native/ugrid/vel_YYYY.pt:
    state      (S, 2, N) float32  u, v at the corners at the end of every step (as year_YYYY.pt's state[:, 4:6])
    start      (2, N)             at the year's start (step -1)
    daily      (days, 2, N)       daily means;  day_last2 (days, 4, N): each day's last two steps (u, v, u, v)
    max_abs    (2, N)             the year's largest |u|, |v| (the velocity bound)
    umask      (N,) bool          wet corners;  first_step
Checked: native.u_to_t of these corner values is year_YYYY.pt's tracer-cell u, v (the first 32 steps).
Run: python ingest_u.py YEAR  (CPU; ~6 GB of memory)
"""
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat

OUT = nat.NATIVE_CACHE / "ugrid"
CHUNK = 16 * 31


def main(year):
    OUT.mkdir(exist_ok=True)
    out_path = OUT / f"vel_{year}.pt"
    if out_path.exists():
        print(f"{year}: done already"); return
    t0 = time.time()
    tmask = np.load("/scratch/pawsey0364/txs156/OM2-emulator/research/joint/vbound/tmask.npy").astype(bool)
    oc = np.flatnonzero(tmask.ravel())
    H, W = tmask.shape
    # the raw corner values: the reader without its u -> t average
    for k in ("usurf", "vsurf"):
        name, kind, _ = nat.RERUN_NAMES[k]
        nat.RERUN_NAMES[k] = (name, kind, False)
    folders = [nat.RERUN / str(year)] + ([nat.RERUN / str(year + 1)] if (nat.RERUN / str(year + 1)).exists() else [])
    rerun = nat.RerunYear(year, folders)
    S, N = rerun.n_steps, len(oc)
    first_step = nat.year_start_step(year)

    def corners(steps):
        x = np.stack([rerun.read(k, steps) for k in ("usurf", "vsurf")], 1)        # (n, 2, H, W), NaN on land
        return x

    raw0 = corners([-1])
    umask_grid = np.isfinite(raw0[0, 0])
    assert not (umask_grid & ~tmask).any(), "a wet corner whose (j, i) is not a tracer ocean cell"
    umask = umask_grid.ravel()[oc]
    at = lambda x: np.nan_to_num(x.reshape(len(x), 2, -1)[:, :, oc]).astype(np.float32)
    state = np.empty((S, 2, N), np.float32)
    max_abs = np.zeros((2, N), np.float32)
    checked = False
    for k0 in range(0, S, CHUNK):
        steps = list(range(k0, min(S, k0 + CHUNK)))
        raw = corners(steps)
        if not checked:     # the ingest's tracer-cell u, v are u_to_t of these
            year_file = torch.load(nat.NATIVE_CACHE / f"year_{year}.pt", weights_only=False, mmap=True)
            ref = year_file["state"][:32, 4:6].numpy()
            mine = nat.u_to_t(raw[:32]).reshape(32, 2, -1)[:, :, oc]
            err = np.abs(np.nan_to_num(mine) - ref).max()
            assert err < 1e-5, f"{year}: u_to_t of the corners differs from the ingest by {err}"
            assert year_file["state"].shape[0] == S, (year_file["state"].shape, S)
            checked = True
        x = at(raw)
        state[k0:k0 + len(steps)] = x
        np.maximum(max_abs, np.abs(x).max(0), out=max_abs)
    D = S // nat.STEPS_PER_DAY
    st = torch.from_numpy(state)
    out = {"state": st, "start": torch.from_numpy(at(raw0)[0]), "max_abs": torch.from_numpy(max_abs),
           "daily": st.view(D, nat.STEPS_PER_DAY, 2, N).mean(1),
           "day_last2": st.view(D, nat.STEPS_PER_DAY, 2, N)[:, -2:].reshape(D, 4, N).clone(),
           "umask": torch.from_numpy(umask), "first_step": first_step}
    torch.save(out, str(out_path) + ".tmp")
    (OUT / f"vel_{year}.pt.tmp").rename(out_path)
    print(f"{year}: {S} steps, {umask.sum()} wet corners of {N} tracer cells, max |u| {max_abs[0].max():.2f} "
          f"|v| {max_abs[1].max():.2f} m/s, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
