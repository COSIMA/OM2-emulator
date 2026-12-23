"""The second pilot: as pilot.py (40 epochs, Experiment.native_pool's settings, 1 node), after the free-run fixes in the
step and the network: the river-mouth transport (NativeStep) and the vector sign flip across the tripole fold in the
first layer (UNet vector_inputs). Run directory pilot2_run; networks every 150 updates in pilot2_run/networks."""
import sys
from pathlib import Path
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native_pool as np_
np_.EPOCHS = 40
np_.RUN = Path("/scratch/pawsey0364/txs156/OM2-emulator/native/pilot2_run")
np_.main()
