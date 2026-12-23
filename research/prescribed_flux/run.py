"""Diagnostic (not a design change): the strict pilot's network (epoch 59) run freely 1981-1990 with ACCESS-OM2's own
surface fluxes in place of the coupler's. The coupler still runs every step; only the fluxes it hands the step (and
the network's flux inputs, made from them) are swapped for the ones MOM applied that step (year_YYYY.pt "coupled").
The emulator's SST can then no longer change its heat and salt input: if the drift of the coupled run
(freerun/strictpilot_1981_1990_e59) largely goes, the SST -> flux -> column loop is where it comes from; if not, the
transport is. One member, as freerun1.py.
    python run.py NETWORK OUT FIRST_YEAR LAST_YEAR"""
import sys
from pathlib import Path
import torch
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
from Experiment import native_freerun as fr

fr.MEMBERS_PER_GPU = 1
BLOCK = 64
_files, _block = {}, {}
_stats = {"n": 0, "diff2": torch.zeros(5, dtype=torch.float64), "true2": torch.zeros(5, dtype=torch.float64)}


def access_fluxes(steps):
    """(B, 5, N) the fluxes MOM applied at global steps (B,) (all rows the same step in a free run)."""
    s = int(steps[0])
    y = int(nat.step_year(torch.tensor([s]).numpy())[0])
    if y not in _files:
        _files.clear()
        _files[y] = torch.load(nat.NATIVE_CACHE / f"year_{y}.pt", weights_only=False, mmap=True)
    d = _files[y]
    k = s - d["first_step"]
    b = k // BLOCK
    if _block.get("key") != (y, b):
        _block["key"], _block["x"] = (y, b), d["coupled"][b * BLOCK:(b + 1) * BLOCK].clone().to(steps.device)
    return _block["x"][k - b * BLOCK][None].expand(len(steps), -1, -1).float()


_forward = nat.NativeCoupler.forward
def forward(self, latest_z, inputs):
    _, own = _forward(self, latest_z, inputs)
    fluxes = access_fluxes(inputs["steps"])
    if _stats["n"] < 16 * 30:                                       # the first 30 days: how far the coupler's were off
        _stats["diff2"] += ((own.double() - fluxes.double()) ** 2).mean((0, 2)).cpu()
        _stats["true2"] += (fluxes.double() ** 2).mean((0, 2)).cpu()
        _stats["n"] += 1
        if _stats["n"] == 16 * 30:
            print("coupler vs ACCESS-OM2 fluxes, first 30 days, rms diff / rms:",
                  [f"{float(a):.3f}" for a in (_stats["diff2"] / _stats["true2"]).sqrt()], flush=True)
    forcing = (fluxes - self.normalisation.flux(inputs["steps"])) / self.normalisation.flux_scale[None, :, None]
    return self.to_grid(forcing.float()), fluxes
nat.NativeCoupler.forward = forward

fr.run(sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
