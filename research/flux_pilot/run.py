"""The surface-flux pilot: NativeStep with the step's surface fluxes acting on SST and SSS over the fitted depth
(SURFACE_DEPTH_PATH), the SST/SSS range limit and the ice limit; from scratch, face_run's first three stages
(5, 15, 40-day windows from ACCESS-OM2's state; no pool stage), 30 epochs on 1 node. Compared with face_run (2 nodes)
at the same updates, then a 3-year free run of RUN/best.pt (the Niger delta and Barrow Strait cells blew up within 2
years without the term). Run directory native/flux_pilot; SMOKE=1: 1 epoch of 2 batches in flux_pilot_smoke."""
import os
import sys
from pathlib import Path
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native_pool as np_
np_.STAGES = np_.STAGES[:3]
np_.EPOCHS = 30
np_.RUN = Path("/scratch/pawsey0364/txs156/OM2-emulator/native/flux_pilot")
if os.environ.get("SMOKE"):
    np_.EPOCHS, np_.BATCHES_PER_EPOCH, np_.VALID_STARTS = 1, 2, 8
    np_.RUN = Path("/scratch/pawsey0364/txs156/OM2-emulator/native/flux_pilot_smoke")
if __name__ == "__main__":
    np_.main()
