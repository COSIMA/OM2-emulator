"""MOM's sea-surface height eta_t every step, at the ocean cells, for the ocean state's 7th variable (2026-12-16):
the ice needs its tilt (CICE's sea-surface slope force), which the joint step set to a constant.
One year per task -> native/ugrid/eta_YYYY.pt, the conventions of year_YYYY.pt (native.ingest_year):
    state  (S, N) float32  at the end of every step;  start (N,): at the year's start (step -1)
    daily  (days, N)       daily means;  day_last2 (days, 2, N): each day's last two steps;  first_step
Read with native.RerunYear as a snapshot field, as the ingest reads SST.
    python ingest_eta.py YEAR   (CPU)"""
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat

OUT = nat.NATIVE_CACHE / "ugrid"
CHUNK = 16 * 31


def main(year):
    out_path = OUT / f"eta_{year}.pt"
    if out_path.exists():
        print(f"{year}: done already"); return
    t0 = time.time()
    tmask = np.load("/scratch/pawsey0364/txs156/OM2-emulator/research/joint/vbound/tmask.npy").astype(bool)
    oc = np.flatnonzero(tmask.ravel())
    nat.RERUN_NAMES["eta"] = ("eta_t", nat.SNAPSHOT, False)
    folders = [nat.RERUN / str(year)] + ([nat.RERUN / str(year + 1)] if (nat.RERUN / str(year + 1)).exists() else [])
    rerun = nat.RerunYear(year, folders)
    S, N = rerun.n_steps, len(oc)
    at = lambda x: x.reshape(len(x), -1)[:, oc].astype(np.float32)
    start = at(rerun.read("eta", [-1]))[0]
    state = np.empty((S, N), np.float32)
    for k0 in range(0, S, CHUNK):
        steps = list(range(k0, min(S, k0 + CHUNK)))
        state[k0:k0 + len(steps)] = at(rerun.read("eta", steps))
    assert np.isfinite(state).all() and np.isfinite(start).all(), "missing eta at ocean cells"
    D = S // nat.STEPS_PER_DAY
    st = torch.from_numpy(state)
    out = {"state": st, "start": torch.from_numpy(start), "first_step": nat.year_start_step(year),
           "daily": st.view(D, nat.STEPS_PER_DAY, N).double().mean(1).float(),
           "day_last2": st.view(D, nat.STEPS_PER_DAY, N)[:, -2:].clone()}
    torch.save(out, str(out_path) + ".tmp")
    (OUT / f"eta_{year}.pt.tmp").rename(out_path)
    print(f"{year}: {S} steps, eta mean {state.mean():.3f} std {state.std():.3f} m, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
