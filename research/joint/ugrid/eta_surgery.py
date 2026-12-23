"""A checkpoint -> the ETA=1 network's (2026-12-16): the ocean UNet's first layer gets 2 zero-weight input channels
(eta at s-2, s-1) before the noise inputs, its last layer 1 zero output (eta's change); so the widened network starts
out exactly as the given one, with eta held. The optimizer's state is dropped (its shapes changed): Adam starts afresh.
    python eta_surgery.py SRC.pt DST.pt"""
import sys, torch
src, dst = sys.argv[1], sys.argv[2]
c = torch.load(src, map_location="cpu", weights_only=False)
n = c["network"]
k = "tendency_network.unet.enc1.conv.weight"
w = n[k]                                       # (64, 24 + 5 + noise, 4, 4)
at = 24 + 5
n[k] = torch.cat([w[:, :at], torch.zeros_like(w[:, :2]), w[:, at:]], 1)
for name in ("weight", "bias"):
    k = f"tendency_network.unet.dec3.conv.{name}"
    n[k] = torch.cat([n[k], torch.zeros_like(n[k][:1])], 0)
out = {"network": n, "ice": c["ice"], "epoch": 0, "updates": 0, "best": float("inf"), "since": 0}
torch.save(out, dst)
print("widened:", tuple(n["tendency_network.unet.enc1.conv.weight"].shape), tuple(n["tendency_network.unet.dec3.conv.weight"].shape))
