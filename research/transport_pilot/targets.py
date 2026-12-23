"""ACCESS-OM2's daily column transport per cell, split as the emulator's step splits a column change (NativeStep):
    T_day = X(end of day) - X(end of the day before) - dt sum F - sum T_p        (J/m2, kg/m2 per day; heat, salt)
the prescribed part T_p summed over the day's steps (its fitted-mean change telescopes; the mean flux and the river
mouths' flux summed; its area-weighted ocean mean removed). What the network's transport (its converged face fluxes,
after the limiter) must add up to over the same days. Complete by construction: MOM's downslope mixing, which no
archived face flux records (research/closure), is in it.
    python targets.py YEAR   -> research/transport_pilot/targets_YEAR.pt  {"day0", "transport" (days, 2, N) float32}"""
import sys
import torch
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
from Experiment import native_pool as pool

year = int(sys.argv[1])
torch.set_num_threads(4)
BLOCK = 64                                              # steps per read (4 days): /scratch is slow at small reads
grid = nat.Grid(pool.MONTHLY_PATH, pool.WEATHER_PATH, pool.RESTORE_TARGET_PATH)
norm = nat.Normalisation(torch.load(nat.NATIVE_CACHE / "normalisation.pt", weights_only=False))
c = nat.NativeCoupler(grid, norm, "cpu")
mouth = nat.river_mouths(c).double()
weight = (c.cell_area / c.cell_area.sum()).double()
data = torch.load(nat.NATIVE_CACHE / f"year_{year}.pt", weights_only=False, mmap=True)
f0, S, D = data["first_step"], data["state"].shape[0], nat.STEPS_PER_DAY
prev_file = nat.NATIVE_CACHE / f"year_{year - 1}.pt"
prev = (torch.load(prev_file, weights_only=False, mmap=True)["state"][-1][:2].double() if prev_file.exists() else None)
out = torch.full((S // D, 2, len(c.ocean_index)), float("nan"))
for b0 in range(0, S, BLOCK):
    st = data["state"][b0:b0 + BLOCK][:, :2].double()
    cp = data["coupled"][b0:b0 + BLOCK][:, nat.COLUMN_FLUXES].double()
    for d0 in range(0, len(st), D):
        k0 = f0 + b0 + d0
        steps = torch.arange(k0, k0 + D)
        mean_last, _ = norm.state(steps[-1:])
        mean_first_b, _ = norm.state(steps[:1], -1)
        fm = norm.flux(steps)[:, nat.COLUMN_FLUXES].double()                                    # (D, 2, N)
        F = cp[d0:d0 + D]
        p = (mean_last[0, :2] - mean_first_b[0, :2] - nat.STEP_SECONDS * fm.sum(0)
             - nat.STEP_SECONDS * ((F - fm) * mouth).sum(0))
        p = p - (p * weight).sum(-1, keepdim=True)
        x1 = st[d0 + D - 1]
        if prev is not None:
            out[(b0 + d0) // D] = (x1 - prev - nat.STEP_SECONDS * F.sum(0) - p).float()
        prev = x1
    if b0 % (BLOCK * 20) == 0:
        print(f"{year}: step {b0} of {S}", flush=True)
torch.save({"day0": f0 // D, "transport": out}, f"/scratch/pawsey0364/txs156/OM2-emulator/research/transport_pilot/targets_{year}.pt")
print(f"{year} saved; finite days {int(torch.isfinite(out[:, 0, 0]).sum())}", flush=True)
