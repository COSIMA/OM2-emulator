"""v14's checkpoints as seeded from v12: the best score and the patience start afresh (another model: v12's best is not its own)"""
import torch
for r in ("pool", "bare"):
    p = f"/scratch/pawsey0364/txs156/OM2-emulator/native/joint_v14_{r}/checkpoint.pt"; s = torch.load(p, map_location="cpu", weights_only=False)
    print(r, "epoch", s["epoch"], "updates", s["updates"], "best", s["best"], "since", s["since"], "-> best inf, since 0"); s["best"], s["since"] = float("inf"), 0; torch.save(s, p + ".tmp"); __import__("os").replace(p + ".tmp", p)
