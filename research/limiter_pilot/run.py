"""The limiter pilot: the growth pilot (research/growth_pilot) carried on from its last checkpoint (epoch 48) for 15
more epochs with the transport limiter in the step (native.LIMIT_MARGIN 1.0, neighbours-only bounds), so the
network learns its transports through the limit the free run applies. ACCESS-OM2's own transport leaves those bounds
on ~1e-4 of cell-steps (research/limiter/truth_check.py); the growth pilot's network, limited only in the free run,
blew up at the Ross Sea shelf by 1986 all the same. Everything else as the growth pilot (growth and drift losses on).
Run directory native/limiter_pilot (a copy of the growth pilot's checkpoint); SMOKE=1: 2 epochs of SMOKE_BATCHES."""
import os
import sys
from pathlib import Path
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native_pool as np_
np_.STAGES = np_.STAGES[:3]
np_.EPOCHS = 64
np_.RUN = Path("/scratch/pawsey0364/txs156/OM2-emulator/native/limiter_pilot")
if os.environ.get("SMOKE"):
    np_.EPOCHS, np_.BATCHES_PER_EPOCH, np_.VALID_STARTS = 51, int(os.environ.get("SMOKE_BATCHES", 2)), 8
    np_.SNAPSHOT_EVERY, np_.DRIFT_DAYS = 1, 60
    np_.RUN = Path("/scratch/pawsey0364/txs156/OM2-emulator/native/limiter_pilot_smoke")
if __name__ == "__main__":
    np_.main()
