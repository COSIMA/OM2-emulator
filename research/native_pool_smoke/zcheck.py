import sys, torch, numpy as np
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
norm = nat.Normalisation(torch.load(nat.NATIVE_CACHE / "normalisation.pt", weights_only=False))
print("state std floor min per var:", norm.state_std_floor.min(-1).values.tolist())
for y in (1970, 1972, 1975, 1977, 1980, 1985):
    d = torch.load(nat.NATIVE_CACHE / f"train_{y}.pt", weights_only=False, mmap=True)
    days = torch.arange(0, d["daily"].shape[0], 30)
    gdays = days + nat.year_start_step(y) // nat.STEPS_PER_DAY
    mean, std = norm.state(gdays * nat.STEPS_PER_DAY + 7)
    z = (d["daily"][days].double() - mean) / std
    mx = z.abs().amax(dim=(0, 2)); rms = z.pow(2).mean(dim=(0, 2)).sqrt()
    print(y, "max|z|", [round(x, 1) for x in mx.tolist()], " rms", [round(x, 2) for x in rms.tolist()])
    # the per-step last2 states too
    l2 = d["day_last2"][days].double().view(len(days), 2, 6, -1)[:, 1]
    mean, std = norm.state(gdays * nat.STEPS_PER_DAY + 15)
    z2 = (l2 - mean) / std
    print("    step states max|z|", [round(x, 1) for x in z2.abs().amax(dim=(0, 2)).tolist()])
