import torch
t = torch.load("/scratch/pawsey0364/txs156/OM2-emulator/native/surface_tie.pt", weights_only=False)
for k in ("k", "w", "depth"):
    x = t[k].double(); print(k, tuple(x.shape), "finite", bool(torch.isfinite(x).all()), "min %.3g max %.3g" % (x.min(), x.max()), "zeros", int((x == 0).sum()))
d = torch.load("/scratch/pawsey0364/txs156/OM2-emulator/native/surface_depth.pt", weights_only=False)["h"].double()
print("h finite", bool(torch.isfinite(d).all()), d.min().item(), d.max().item())
r = torch.load("/scratch/pawsey0364/txs156/OM2-emulator/native/surface_range.pt", weights_only=False)
print("range finite", bool(torch.isfinite(r["lo"]).all() and torch.isfinite(r["hi"]).all()))
