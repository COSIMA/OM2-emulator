import torch, os
N = "/scratch/pawsey0364/txs156/OM2-emulator/native/"
s = torch.load(N + "joint_v5/checkpoint.pt", map_location="cpu", weights_only=False); print("from epoch", s["epoch"], "updates", s["updates"])
s["best"], s["since"] = float("inf"), 0        # their scores are not comparable with epoch 26's
for r in ("joint_v5_testA", "joint_v5_testB"):
    os.makedirs(N + r, exist_ok=True); assert not os.path.exists(N + r + "/checkpoint.pt"); torch.save(s, N + r + "/checkpoint.pt")
