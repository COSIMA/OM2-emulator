"""The growth pilot: the drift pilot (research/drift_pilot) carried on from its last checkpoint (epoch 33, 40-day
windows, its drift weights) for 15 more epochs with the growth loss (native_pool: GROWTH_MODES, GROWTH_WEIGHT): the
drift check also breeds the network's fastest-growing perturbations (research/stability), and every gradient day a
perturbed twin of each start runs the day too, its growth penalised. Compared with the drift pilot's free run, which
went astray on 2 December 1983 at the Weddell shelf. Run directory native/growth_pilot (a copy of the drift pilot's
checkpoint); SMOKE=1: 2 epochs of 2 batches, a 60-day drift check (2 breeding cycles) at the start and after each."""
import os
import sys
from pathlib import Path
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native_pool as np_
np_.STAGES = np_.STAGES[:3]
np_.EPOCHS = 49
np_.RUN = Path("/scratch/pawsey0364/txs156/OM2-emulator/native/growth_pilot")
if os.environ.get("SMOKE"):
    np_.EPOCHS, np_.BATCHES_PER_EPOCH, np_.VALID_STARTS = 35, int(os.environ.get("SMOKE_BATCHES", 2)), 8
    np_.SNAPSHOT_EVERY, np_.DRIFT_DAYS = 1, 60
    np_.RUN = Path("/scratch/pawsey0364/txs156/OM2-emulator/native/growth_pilot_smoke")
if os.environ.get("SMOKE"):          # every update's gradient norm (finite once the loss scaler has backed off?)
    import torch
    _clip = torch.nn.utils.clip_grad_norm_
    def _logged(parameters, max_norm, *a, **k):
        n = _clip(parameters, max_norm, *a, **k)
        if int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", 0))) == 0:
            print(f"grad norm {float(n):.3g}", flush=True)
        return n
    torch.nn.utils.clip_grad_norm_ = _logged
if __name__ == "__main__":
    np_.main()
