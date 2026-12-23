"""The fourth pilot: the face-transport step (NativeStep with FaceTransport: the network gives the column transports
across cell faces, so their ocean total is exactly 0 and no network bias is spread over the globe). Pilot 2's
settings (Experiment.native_pool's, 1 node) from the start of the schedule, but 30 epochs (pilot 2's 900-update
network was the end of epoch 29) and no stage beyond (40, 10, 90): the 365-day stage damaged pilot 3. The pool's runs
damped as the free runs (Pool.build, as pilot 3). The network starts from pilot 2's 900-update one, its surface outputs
kept and its four transport outputs zero (research/face_transport/check.py); the optimizer starts fresh.
The readiness test never passed in the 5-day stage: from the warm start validation never improved by PLATEAU
on its first epoch (0.320 -> 0.314 best, 0.322 by epoch 10), so the run would have stayed on 5-day windows. The first
job (54270495) was stopped after epoch 10 and the run moved on to stage (40, 10, 0) (MOVE_TO_LEVEL, once; the epoch
10 checkpoint kept as checkpoint_epoch10_stage0.pt). Run directory pilot4_run; networks every 150 updates in pilot4_run/networks."""
import sys
from pathlib import Path
import torch
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
from Experiment import native_pool as np_
SEED = nat.NATIVE_CACHE / "face_seed" / "network_from_pilot2_u00900.pt"
np_.EPOCHS = 30
np_.STAGES = np_.STAGES[:4]
np_.RUN = Path("/scratch/pawsey0364/txs156/OM2-emulator/native/pilot4_run")
_fresh = nat.native_network
def _seeded(width_multiplier):
    network = _fresh(width_multiplier)
    network.load_state_dict(torch.load(SEED, map_location="cpu", weights_only=True))
    return network
nat.native_network = _seeded
MOVE_TO_LEVEL = 2
if __name__ == "__main__":
    import math, os, time
    checkpoint, moved = np_.RUN / "checkpoint.pt", np_.RUN / f"moved_to_level{MOVE_TO_LEVEL}"
    if int(os.environ.get("SLURM_PROCID", 0)) == 0 and not moved.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        print("moving from stage level", saved["level"], "at epoch", saved["epoch"], "to", MOVE_TO_LEVEL, flush=True)
        saved.update(level=MOVE_TO_LEVEL, best_valid=math.inf, since_best=0, improved=False)
        torch.save(saved, str(checkpoint) + ".tmp")
        os.replace(str(checkpoint) + ".tmp", checkpoint)
        moved.touch()
    while not moved.exists():                 # the other ranks wait for the moved checkpoint
        time.sleep(2)
    np_.main()
