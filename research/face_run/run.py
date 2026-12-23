"""The face-transport training: Experiment.native_pool as it stands (the face-transport step with the SST freezing
limit, best-network saving, the pool stages at POOL_LR_FACTOR x LR, the pool's runs damped), from scratch, on 2 nodes
(16 GCDs), 100 epochs (3,000 updates). No stage beyond (40, 10, 90): the 365-day stage damaged pilot 3, and pilot 4 got
worse in the 90-day one at the full learning rate. Run directory native/face_run; RUN/best.pt the best-validation
network, RUN/networks every 150 updates."""
import sys
from pathlib import Path
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native_pool as np_
np_.STAGES = np_.STAGES[:4]
np_.RUN = Path("/scratch/pawsey0364/txs156/OM2-emulator/native/face_run")
if __name__ == "__main__":
    np_.main()
