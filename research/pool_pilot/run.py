"""The pool pilot: the strict pilot (research/strict_pilot, the strict transport limit in the step) carried on from its
last checkpoint (epoch 59) in the pool stages: half the batches start from the network's own free runs, up to 90 days
old (native_pool.Pool), and are scored against ACCESS-OM2 over the following 10 days, so the network learns its way
back from the states it drifts into; the other half the 40-day window from ACCESS-OM2's state (ANCHOR). Every run so
far trained only from ACCESS-OM2's states, and drifted on regardless of the limit (strict pilot: the Ross Sea shelf
cooling together, 1988-1990). A 365-day stage follows the 90-day one when the readiness test passes. The checkpoint is
moved to stage 4 (90 days) by patch.py. Run directory native/pool_pilot."""
import os
import sys
from pathlib import Path
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native_pool as np_
np_.STAGES = np_.STAGES + [(10, 10, 365)]
np_.EPOCHS = 68
np_.RUN = Path("/scratch/pawsey0364/txs156/OM2-emulator/native/pool_pilot")
if __name__ == "__main__":
    np_.main()
