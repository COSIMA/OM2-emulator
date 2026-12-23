"""Where (which cells) the salt budget misses on the bad steps of a year."""
import sys
import numpy as np
import torch
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
from Experiment import native_pool as pool

grid = nat.Grid(pool.MONTHLY_PATH, pool.WEATHER_PATH, pool.RESTORE_TARGET_PATH)
lat, lon = np.asarray(grid.lat).ravel()[grid.ocean_cells] if hasattr(grid, "lat") else None, None
for y, k in [(1989, 4823), (2012, 596), (2016, 5188), (2017, 289)]:
    d = torch.load(nat.NATIVE_CACHE / f"year_{y}.pt", weights_only=False, mmap=True)
    for s in (k, k + 8):
        change = (d["state"][s, 1] - d["state"][s - 1, 1])
        put_in = nat.STEP_SECONDS * d["coupled"][s, nat.COLUMN_FLUXES[1]].double()
        miss = (change - put_in) * torch.from_numpy(grid.area)
        top = torch.topk(miss.abs(), 5)
        print(y, s, "total miss", float(miss.sum()), "top5 share", float(top.values.sum() / miss.abs().sum()),
              "cells", top.indices.tolist(), "sss there", d["state"][s, 3, top.indices].tolist(),
              "lat", [float(lat[i]) for i in top.indices] if lat is not None else "?", flush=True)
