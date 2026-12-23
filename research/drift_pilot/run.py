"""The drift pilot: the tie pilot's step (surface-flux anomaly term, column-surface tie, harmonic face scales, range
and ice limits) and schedule (from scratch, 5/15/40-day windows, 34 epochs on 2 nodes), with the drift loss: a 1-year
free-run drift check every 5 epochs and before every stage change, whose drifting cells are weighted in the loss
from then on, with a bias term (native_pool: DRIFT_ALPHA, DRIFT_CAP, BIAS_WEIGHT). Compared with the tie pilot (no
drift loss), which went astray in August 1983 at Barrow Strait. Run directory native/drift_pilot; SMOKE=1: 2 epochs
of 2 batches, a 100-day drift check after each (the second epoch trains with the drift loss)."""
import os
import sys
from pathlib import Path
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native_pool as np_
np_.STAGES = np_.STAGES[:3]
np_.EPOCHS = 34
np_.RUN = Path("/scratch/pawsey0364/txs156/OM2-emulator/native/drift_pilot")
if os.environ.get("SMOKE"):
    np_.EPOCHS, np_.BATCHES_PER_EPOCH, np_.VALID_STARTS = 2, 2, 8
    np_.SNAPSHOT_EVERY, np_.DRIFT_DAYS = 1, 100
    np_.RUN = Path("/scratch/pawsey0364/txs156/OM2-emulator/native/drift_pilot_smoke")
if __name__ == "__main__":
    np_.main()
