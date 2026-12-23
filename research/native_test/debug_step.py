import sys, torch
from pathlib import Path
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat, native_train as nt
T = Path("/scratch/pawsey0364/txs156/OM2-emulator/research/native_test")
nat.RERUN, nat.NATIVE_CACHE = T / "rerun", T / "native"
dev = torch.device("cuda", 0)
grid, norm, coupler, step, window = nt.build(dev)
data = nat.StepData([1970], grid, norm, cache=nat.NATIVE_CACHE)
fin = lambda name, x: print(f"{name:28s} finite {bool(torch.isfinite(x).all())} max|x| {x.float().abs().max().item():.3g} shape {tuple(x.shape)}", flush=True)
first = torch.tensor([100, 200]) * 16
mem = data.true_memory(first, dev, coupler.to_grid, coupler.at_ocean)
fin("ring", mem.ring); fin("last2", mem.last2)
inputs = data.inputs(first, dev)
for k, v in inputs.items(): fin("input " + k, v.float())
for ac in (False, True):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=ac):
        forcing, fluxes = coupler(mem.last2[:, -6:], inputs)
        fin(f"[{ac}] forcing", forcing); fin(f"[{ac}] fluxes", fluxes)
        prior = mem.prior(coupler.to_grid); fin(f"[{ac}] prior", prior)
        pred = step(prior, forcing, inputs["steps"], fluxes[:, :2]); fin(f"[{ac}] pred", pred)
        m, s = norm.state(inputs["steps"]); fin("std min", s.min()[None]); fin("mean", m)
