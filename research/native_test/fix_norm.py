import torch
p = "/scratch/pawsey0364/txs156/OM2-emulator/research/native_test/native/normalisation.pt"
n = torch.load(p, weights_only=False); print("before", n["flux_scale"]); n["flux_scale"][4] = 1e-3; torch.save(n, p); print("after", n["flux_scale"])
