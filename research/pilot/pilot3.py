"""The third pilot: pilot 2's last stage again, from its 900-update network (end of epoch 29, the last before the pool
stage), now with the free runs' dissipation in the pool's runs (Pool.build). Stage (40, 10, 90) from epoch 30 to 39,
as pilot 2. The optimizer and scaler state are pilot 2's last (its Adam moments; the network is the 900-update one).
Run directory pilot3_run; networks every 150 updates in pilot3_run/networks."""
import sys, math
from pathlib import Path
import torch
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native_pool as np_
np_.EPOCHS = 40
np_.RUN = Path("/scratch/pawsey0364/txs156/OM2-emulator/native/pilot3_run")
if __name__ == "__main__":
    import os
    checkpoint = np_.RUN / "checkpoint.pt"
    if int(os.environ.get("SLURM_PROCID", 0)) == 0 and not checkpoint.exists():
        np_.RUN.mkdir(parents=True, exist_ok=True)
        pilot2 = Path("/scratch/pawsey0364/txs156/OM2-emulator/native/pilot2_run")
        saved = torch.load(pilot2 / "checkpoint.pt", map_location="cpu", weights_only=False)
        saved["network"] = torch.load(pilot2 / "networks" / "updates00900.pt", map_location="cpu", weights_only=True)
        saved.update(epoch=29, updates=900, level=3, best_valid=math.inf, since_best=0, improved=False)
        torch.save(saved, str(checkpoint) + ".tmp")
        os.replace(str(checkpoint) + ".tmp", checkpoint)
    if int(os.environ.get("SLURM_NTASKS", 1)) > 1:   # the others wait for the seeded checkpoint
        import time
        while not checkpoint.exists():
            time.sleep(2)
        time.sleep(5)
    np_.main()
