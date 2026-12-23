"""The pilot: the first 20 epochs (600 gradient steps) of the full training run (Experiment.native_pool, unchanged
settings), in its own run directory. The full run carries on from it: copy pilot_run to pool_run and resubmit
jobs/native_pool_train.slurm. Networks at 150, 300, 450 and 600 steps go to pilot_run/networks (convergence checks)."""
import sys
from pathlib import Path
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native_pool as np_
np_.EPOCHS = 40
np_.RUN = Path("/scratch/pawsey0364/txs156/OM2-emulator/native/pilot_run")
np_.main()
