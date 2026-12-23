"""A one-member free run (native_freerun.run with MEMBERS_PER_GPU 1, on one GPU): the ensemble members stay within
~1e-3 of each other, so one is the run; 1/8 the cost, and per simulated day 2x faster than 8 members a GPU (bench.py).
    python freerun1.py NETWORK OUT FIRST_YEAR LAST_YEAR"""
import sys
from pathlib import Path
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native_freerun as fr
import torch
fr.MEMBERS_PER_GPU = 1
network, out = Path(sys.argv[1]), Path(sys.argv[2])
saved = torch.load(network, map_location="cpu", weights_only=False)
if "network" in saved:                     # a training checkpoint: its network, saved beside it as epochNN.pt
    network = network.parent / f"epoch{saved['epoch']}.pt"
    torch.save(saved["network"], network)
    out = out.parent / f"{out.name}_e{saved['epoch']}"
    print(f"checkpoint epoch {saved['epoch']} -> {network}", flush=True)
fr.run(str(network), out, int(sys.argv[3]), int(sys.argv[4]))
