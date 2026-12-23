import torch
for f in ["/scratch/pawsey0364/txs156/OM2-emulator/native/year_1981.pt", "/scratch/pawsey0364/txs156/OM2-emulator/native/train_1981.pt"]:
    d = torch.load(f, weights_only=False, mmap=True)
    print(f, {k: (tuple(v.shape), str(v.dtype)) if hasattr(v, "shape") else v if isinstance(v, (int, float, str)) else type(v).__name__ for k, v in d.items()})
