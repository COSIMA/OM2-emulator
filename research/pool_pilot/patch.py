"""Move the pool pilot's copied checkpoint to stage 4 (the 90-day pool) with a fresh readiness test (once)."""
import math
import torch
p = "/scratch/pawsey0364/txs156/OM2-emulator/native/pool_pilot/checkpoint.pt"
c = torch.load(p, map_location="cpu", weights_only=False)
if c["level"] < 4:
    print(f"checkpoint epoch {c['epoch']}: level {c['level']} -> 4", flush=True)
    c.update(level=4, best_valid=math.inf, since_best=0, improved=False)
    torch.save(c, p + ".tmp")
    import os; os.replace(p + ".tmp", p)
else:
    print(f"checkpoint epoch {c['epoch']} already at level {c['level']}", flush=True)
