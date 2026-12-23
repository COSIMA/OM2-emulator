"""Smoke test of Experiment.native_pool on one gpu-dev node: the real code, scaled down (years, epochs, stages)."""
import sys
from pathlib import Path
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native_pool as np_
np_.TRAIN_YEARS, np_.VALID_YEAR = (1970, 1975), 1976
np_.EPOCHS = 14
np_.BATCHES_PER_EPOCH = 20
np_.STAGES = [(5, 5, 0), (15, 5, 0), (40, 10, 0), (40, 10, 30)]   # the real curriculum's first stages, a 30-day pool
np_.PATIENCE = 2                          # real readiness test, a little less patient
np_.POOL_EVERY = 2
np_.RUN = Path("/scratch/pawsey0364/txs156/OM2-emulator/research/native_pool_smoke/run")
np_.main()
