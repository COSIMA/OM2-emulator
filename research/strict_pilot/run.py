"""The strict pilot: the limiter pilot (research/limiter_pilot) carried on from its last checkpoint (epoch 54) for 5
more epochs with the strict transport limit in the step (native.LIMIT_MARGIN 0, the cell's own column mean in the
range: a discrete maximum principle). The limiter pilot's looser bound (neighbours' range x 2) let the Ross Sea
polynya dipole run away by 1987; the strict one held an untrained network 10 years but trimmed ~3.5% of its steps.
Here the network learns inside it. Run directory native/strict_pilot (a copy of the limiter pilot's checkpoint)."""
import os
import sys
from pathlib import Path
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native_pool as np_
np_.STAGES = np_.STAGES[:3]
np_.EPOCHS = 60
np_.RUN = Path("/scratch/pawsey0364/txs156/OM2-emulator/native/strict_pilot")
if os.environ.get("SMOKE"):
    np_.EPOCHS, np_.BATCHES_PER_EPOCH, np_.VALID_STARTS = 51, int(os.environ.get("SMOKE_BATCHES", 2)), 8
    np_.SNAPSHOT_EVERY, np_.DRIFT_DAYS = 1, 60
    np_.RUN = Path("/scratch/pawsey0364/txs156/OM2-emulator/native/strict_pilot_smoke")
if __name__ == "__main__":
    np_.main()
