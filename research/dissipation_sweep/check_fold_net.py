"""The U-Net with vector_inputs: builds, loads an old network's weights, and its fold padding flips exactly the u, v and
wind-stress inputs (a field equal to its fold mirror with the sign flipped then pads as continuous)."""
import os, sys, torch
os.environ["TORCH_COMPILE_DISABLE"] = "1"
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
from Experiment import native_pool as pool
torch.Tensor.pin_memory = lambda self, *a, **k: self
grid, norm, c, step, *_ = pool.build(torch.device("cpu"))
step.network.load_state_dict(torch.load("/scratch/pawsey0364/txs156/OM2-emulator/native/pilot_run/networks/updates01200.pt", map_location="cpu", weights_only=True))
enc1 = step.network.tendency_network.enc1
print("vector inputs:", nat.NETWORK_VECTOR_INPUTS, " fold_sign -1 at:", torch.nonzero(enc1.fold_sign.flatten() < 0).flatten().tolist())
x = torch.randn(1, 29, *grid.mask.shape); m = torch.from_numpy(grid.mask.astype("float32"))[None, None]
y1, _ = enc1(x, m)
enc1.fold_sign = None; y0, _ = enc1(x, m)
print("output rows that change with the flip (expect only the top):", torch.nonzero((y1 - y0).abs().amax(dim=(0, 1, 3)) > 0).flatten().tolist(), "of", y1.shape[-2])
