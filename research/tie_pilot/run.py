"""The tie pilot: NativeStep with the surface-flux anomaly term (SURFACE_DEPTH_PATH), the column-surface tie
(SURFACE_TIE_PATH), harmonic-mean face scales, and the range and ice limits; from scratch, face_run's first three
stages (5, 15, 40-day windows; no pool stage), 34 epochs (1,020 updates: face_run's best was at 1,020) on 2 nodes as
face_run, so the two compare update for update. Then a 3-year free run of RUN/best.pt. Run directory native/tie_pilot;
SMOKE=1: 1 epoch of 2 batches in tie_pilot_smoke."""
import os
import sys
from pathlib import Path
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native_pool as np_
np_.STAGES = np_.STAGES[:3]
np_.EPOCHS = 34
np_.RUN = Path("/scratch/pawsey0364/txs156/OM2-emulator/native/tie_pilot")
if os.environ.get("SMOKE"):
    np_.EPOCHS, np_.BATCHES_PER_EPOCH, np_.VALID_STARTS = 1, 2, 8
    np_.RUN = Path("/scratch/pawsey0364/txs156/OM2-emulator/native/tie_pilot_smoke")
    np_.SNAPSHOT_EVERY, np_.DRIFT_DAYS = 1, 100           # the drift check too, short
if __name__ == "__main__":
    np_.main()
