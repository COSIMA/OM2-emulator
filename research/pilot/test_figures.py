"""Test of paper/figures.py on CPU: ACCESS-OM2's 1981-82 reduced (native_freerun.accessom2), and 4 fake members
(ACCESS-OM2 plus noise, one marked astray), then every figure."""
import sys
from pathlib import Path
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/paper")
import torch
from Experiment import native_freerun as fr
import figures
out = Path("/scratch/pawsey0364/txs156/OM2-emulator/research/pilot/test_figures")
if not (out / "accessom2.pt").exists():
    fr.accessom2(out, 1981, 1982)
t = torch.load(out / "accessom2.pt", weights_only=False)
g = torch.Generator().manual_seed(0)
for m in range(4):
    noise = 0.05 * m
    d = {**t, "daily": t["daily"] * (1 + 1e-4 * noise * torch.randn(t["daily"].shape, generator=g, dtype=torch.float64)),
         "monthly": t["monthly"] + noise * torch.randn(t["monthly"].shape, generator=g) * t["monthly"].std((0, 2), keepdim=True),
         "astray_day": 9000 if m == 3 else -1, "network": "fake"}
    torch.save(d, out / f"member_{m:03d}.pt")
print(figures.make_all(out, out / "figures"))
