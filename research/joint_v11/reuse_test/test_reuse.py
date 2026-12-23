import os, torch
torch.Tensor.pin_memory = lambda self, *a, **k: self
torch.cuda.empty_cache = lambda: None; torch.cuda.synchronize = lambda *a, **k: None
import full; from pathlib import Path; full.npl.WEATHER_PATH = Path("/scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt")
dev = torch.device("cpu"); grid, norm, *_ = full.build(dev)
mk = lambda lo, hi: full.cached(("train", lo, hi), lambda: full.GpuData(grid, norm, dev, lo, hi), lambda d: None)
d1, _ = mk(9000, 9010); p1 = {k: v.data_ptr() for k, v in d1.cache.items()}; a = d1.cache["rest"][3].clone()
ref = full.GpuData(grid, norm, dev, 9020, 9029)
d2, _ = mk(9020, 9029); p2 = {k: v.data_ptr() for k, v in d2.cache.items()}
print("REUSE same memory:", all(p1[k] == p2[k] for k in p1), "; same values as a fresh load:", all(torch.equal(d2.cache[k], ref.cache[k]) for k in ref.cache), "; n", d1.n, d2.n, flush=True)
d3, _ = mk(9100, 9113); print("REUSE larger block (no fit) fresh:", d3.n, d3.cache["rest"].shape, all(torch.equal(d3.cache[k], full.GpuData(grid, norm, dev, 9100, 9113).cache[k]) for k in d3.cache), flush=True)
