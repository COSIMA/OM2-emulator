"""Per-step budget miss of ingested years: which steps break the column budgets."""
import sys
import torch
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
from Experiment import native_pool as pool

grid = nat.Grid(pool.MONTHLY_PATH, pool.WEATHER_PATH, pool.RESTORE_TARGET_PATH)
w = torch.from_numpy(grid.area).double()
for y in map(int, sys.argv[1:]):
    d = torch.load(nat.NATIVE_CACHE / f"year_{y}.pt", weights_only=False, mmap=True)
    S = d["state"].shape[0]
    before = torch.cat([d["start"][None, :2], d["state"][:-1, :2]])
    change = ((d["state"][:, :2] - before) * w).sum(-1)
    put_in = nat.STEP_SECONDS * (d["coupled"][:, nat.COLUMN_FLUXES].double() * w).sum(-1)
    miss = (change - put_in).abs() / put_in.pow(2).mean(0).sqrt()
    bad = torch.nonzero((miss > 1e-4).any(1)).flatten()
    print(y, "steps", S, "bad", len(bad), "first", bad[:10].tolist(), "days", sorted({int(k) // 16 for k in bad})[:20],
          "max miss", miss.max(0).values.tolist(), flush=True)
