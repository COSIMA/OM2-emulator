"""The pool-change pilot: Experiment.native_pool's pool stages as now (pool starts scored on their change, ages up to
30 then 90 days, 10-day windows with gradients through all 10, every second batch a 40-day window from ACCESS-OM2's
state, the pool built once per stage), from the face-transport run's best network (native/face_run/best.pt, epoch
33: 40-day validation 0.2957, day 40 0.466), on 2 nodes as that run, 20 epochs (600 updates). The optimizer starts
fresh (its warm-up again). The question: does validation hold or improve where face_run's pool stage made it worse
(0.2957 -> 0.846 in 21 epochs)? Run directory native/pool_change; SMOKE=1: 1 epoch of 2 batches in pool_change_smoke."""
import os
import sys
from pathlib import Path
import torch
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
from Experiment import native_pool as np_
SEED = Path("/scratch/pawsey0364/txs156/OM2-emulator/native/face_run/best.pt")
np_.STAGES = np_.STAGES[3:]                       # the pool stages only: (10, 10, 30), (10, 10, 90)
np_.EPOCHS = 20
np_.RUN = Path("/scratch/pawsey0364/txs156/OM2-emulator/native/pool_change")
if os.environ.get("SMOKE"):
    np_.EPOCHS, np_.BATCHES_PER_EPOCH, np_.VALID_STARTS = 1, 2, 8
    np_.RUN = Path("/scratch/pawsey0364/txs156/OM2-emulator/native/pool_change_smoke")
_fresh = nat.native_network
def _seeded(width_multiplier):
    network = _fresh(width_multiplier)
    network.load_state_dict(torch.load(SEED, map_location="cpu", weights_only=True))
    return network
nat.native_network = _seeded
if __name__ == "__main__":
    np_.main()
