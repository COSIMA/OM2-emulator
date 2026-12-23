"""ACCESS-OM2's SST above its freezing line (SST + 0.054 SSS) against the step's ice fraction: per step, every ocean
cell, years YEARS. Prints by ice-fraction bin: quantiles and max of the margin; and the bound max(margin)/(1 - aice)."""
import numpy as np, torch
YEARS = [1971, 1975, 1980, 1981]
EDGES = np.array([0, 0.05, 0.15, 0.3, 0.5, 0.7, 0.85, 0.9, 0.95, 0.98, 0.99, 0.995, 1.0001])
Q = [0.5, 0.99, 0.999, 0.9999]
for y in YEARS + ["all"]:
    if y != "all":
        d = torch.load(f"/scratch/pawsey0364/txs156/OM2-emulator/native/year_{y}.pt", weights_only=False, mmap=True)
        per_bin = [[] for _ in range(len(EDGES) - 1)]; ratio = []
        for s in range(0, d["aice"].shape[0], 292):
            st = d["state"][s:s + 292]
            m = (st[:, 2] + 0.054 * st[:, 3]).numpy().ravel()
            a = d["aice"][s:s + 292].double().numpy().ravel()
            b = np.digitize(a, EDGES) - 1
            for k in range(len(EDGES) - 1):
                sel = m[b == k]
                per_bin[k].append(sel[np.random.default_rng(s).random(len(sel)) < 0.05] if len(sel) > 4e6 else sel)
            hi = a > 0.5
            ratio.append(np.max(m[hi] / np.maximum(1 - a[hi], 1e-3)) if hi.any() else 0)
        res = [np.concatenate(p) for p in per_bin]
        globals().setdefault("ALL", [[] for _ in res])
        for k in range(len(res)): ALL[k].append(res[k])
    else:
        res = [np.concatenate(p) for p in ALL]
    print(f"\n#### {y}: margin above freezing (degC) by ice fraction (step)")
    for k, r in enumerate(res):
        if len(r) == 0: continue
        qs = " ".join(f"p{q*100:g} {np.quantile(r, q):+.3f}" for q in Q)
        print(f"  aice [{EDGES[k]:.3f},{min(EDGES[k+1],1):.3f}): n {len(r):>10d}  {qs}  max {r.max():+.3f}  min {r.min():+.3f}")
    if y != "all":
        print("  max of margin/(1-aice) where aice>0.5:", f"{max(ratio):.2f}")
