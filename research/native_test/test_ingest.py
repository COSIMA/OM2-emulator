import sys, time
from pathlib import Path
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat, native_train as nt
T = Path("/scratch/pawsey0364/txs156/OM2-emulator/research/native_test")
nat.RERUN, nat.NATIVE_CACHE, nat.FIT_YEARS = T / "rerun", T / "native", (1970, 1970)
t0 = time.time()
grid = nat.Grid(nt.MONTHLY_PATH, nt.WEATHER_PATH, nt.RESTORE_TARGET_PATH)
print("grid", f"{time.time()-t0:.0f} s; pending", nat.pending_years(nat.RERUN, nat.NATIVE_CACHE), flush=True)
nat.ingest_year(1970, grid, out_dir=nat.NATIVE_CACHE)
print(f"ingested in {time.time()-t0:.0f} s", flush=True)
n = nat.fit_normalisation(grid, years=[1970], cache=nat.NATIVE_CACHE)
print(f"normalisation in {time.time()-t0:.0f} s; flux scale", n["flux_scale"].tolist(), flush=True)
# z-scores of a few steps: should be O(1)
import torch
data = torch.load(nat.NATIVE_CACHE / "year_1970.pt", weights_only=False, mmap=True)
norm = nat.Normalisation(n)
steps = torch.tensor([100, 2000, 4000, 5800])
mean, std = norm.state(steps)
z = (data["state"][steps] - mean) / std
print("state z rms per variable:", z.pow(2).mean((0, 2)).sqrt().tolist(), "max", z.abs().amax((0, 2)).tolist())
f = (data["coupled"][steps] - norm.flux(steps)) / norm.flux_scale[None, :, None]
print("flux z rms:", f.pow(2).mean((0, 2)).sqrt().tolist())
