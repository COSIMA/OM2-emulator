"""ACCESS-OM2's own column budget over the region (common.region), split as the emulator's step splits it: surface flux
(its non-bulk part, `rest`, and the rest of the coupled flux), prescribed part, transport (the change left over).
Every step of each year; the region's cells only (the prescribed part's global-mean removal from a full read once a
day). Also the region's daily SST, SSS, sea ice.
Reads whole blocks of steps (contiguous; /scratch is slow at small scattered reads) and keeps the region's cells.
    python truth.py YEAR     -> research/budget/truth_YEAR.pt (the step before 1 January from YEAR-1's file)"""
import sys
import torch
import common
from common import nat, pool

first = last = int(sys.argv[1])
torch.set_num_threads(4)
BLOCK = 64
grid = nat.Grid(pool.MONTHLY_PATH, pool.WEATHER_PATH, pool.RESTORE_TARGET_PATH)
norm = nat.Normalisation(torch.load(nat.NATIVE_CACHE / "normalisation.pt", weights_only=False))
c = nat.NativeCoupler(grid, norm, "cpu")
mouth = nat.river_mouths(c).double()
area = c.cell_area.double()
weight = area / area.sum()
mean_salt, _ = norm.state(torch.arange(0, 365 * nat.STEPS_PER_DAY, nat.STEPS_PER_DAY) + nat.year_start_step(1975))
depth = (mean_salt[:, 1].mean(0) / (nat.RHO0 * nat.S_REF)).double().numpy()
sel, lat, lon = common.region(grid.ocean_cells, depth)
idx = torch.nonzero(sel).flatten()
lo, hi = int(idx.min()), int(idx.max()) + 1            # the region's span of the cell index (southern rows: narrow)
rel = idx - lo
print(f"region span {hi - lo} cells", flush=True)
a = area[idx]
w = a / a.sum()
print(f"region: {len(idx)} cells, {float(a.sum()) / 1e9:.0f} thousand km2", flush=True)
daily = {k: [] for k in common.TERMS[:4] + ["sst", "sss", "aice", "heat", "salt"]}
day0 = None
for year in range(first, last + 1):
    data = torch.load(nat.NATIVE_CACHE / f"year_{year}.pt", weights_only=False, mmap=True)
    f0, S = data["first_step"], data["state"].shape[0]
    if day0 is None:
        day0 = f0 // nat.STEPS_PER_DAY
        before = torch.load(nat.NATIVE_CACHE / f"year_{year - 1}.pt", weights_only=False, mmap=True)["state"]
        prev = before[-1].clone()[:, lo:hi][:, rel].double()
    cache = {}

    def block(name, k):
        """Rows k .. of `name`, the region's cells: read BLOCK whole steps at a time (contiguous)."""
        b = k // BLOCK
        if cache.get(name, (None,))[0] != b:
            x = data[name][b * BLOCK:(b + 1) * BLOCK].clone()
            cache[name] = (b, x[..., lo:hi][..., rel].double(), x if name == "coupled" else None)
        return cache[name]
    for d0 in range(0, S, nat.STEPS_PER_DAY):
        # the prescribed part's global mean this day (its mouths' flux from the day's middle step, full read)
        k_mid = min(d0 + nat.STEPS_PER_DAY // 2, S - 1)
        s_mid = torch.tensor([f0 + k_mid])
        b, _, full = block("coupled", k_mid)
        Fm = full[k_mid - b * BLOCK].double()[[0, 4]][None]
        global_mean = (common.prescribed(norm, s_mid, Fm, mouth, torch.zeros_like(weight))[0] * weight).sum(-1)   # (2,)
        steps = torch.arange(d0, min(d0 + nat.STEPS_PER_DAY, S))
        acc = {k: torch.zeros(2, dtype=torch.float64) for k in common.TERMS[:4]}
        n = len(steps)
        rows = lambda name: block(name, d0)[1][d0 - block(name, d0)[0] * BLOCK:][:n]    # BLOCK is a multiple of a day
        st, cp, rs = rows("state"), rows("coupled")[:, [0, 4]], rows("rest")[:, [0, 4]]
        ai = rows("aice") if "aice" in data else None
        for j, k in enumerate(steps.tolist()):
            s = torch.tensor([f0 + k])
            mean, _ = norm.state(s); mean_b, _ = norm.state(s, -1)
            fm = norm.flux(s)[0][[0, 4]][:, idx].double()
            p = (mean[0, :2][:, idx] - mean_b[0, :2][:, idx] - nat.STEP_SECONDS * fm) - nat.STEP_SECONDS * (cp[j] - fm) * mouth[idx]
            p = p - global_mean[:, None]
            x0 = prev if j == 0 else st[j - 1]
            T = st[j, :2] - x0[:2] - nat.STEP_SECONDS * cp[j] - p
            for name, v in (("surface_rest", nat.STEP_SECONDS * rs[j]), ("surface_bulk", nat.STEP_SECONDS * (cp[j] - rs[j])),
                            ("prescribed", p), ("transport", T)):
                acc[name] += (v * a).sum(-1)
        prev = st[-1]
        for name in common.TERMS[:4]:
            daily[name].append(acc[name])
        daily["sst"].append((st[:, 2] * w).sum(-1).mean()); daily["sss"].append((st[:, 3] * w).sum(-1).mean())
        daily["heat"].append((st[:, 0] * a).sum(-1).mean()); daily["salt"].append((st[:, 1] * a).sum(-1).mean())
        daily["aice"].append((ai * w).sum(-1).mean() if ai is not None else torch.tensor(float("nan")))
    print(f"{year} done", flush=True)
torch.save({"day0": day0, "daily": {k: torch.stack(v) for k, v in daily.items()}, "region": sel, "lat": lat, "lon": lon,
            "depth": depth}, f"/scratch/pawsey0364/txs156/OM2-emulator/research/budget/truth_{first}.pt")
print("saved", flush=True)
