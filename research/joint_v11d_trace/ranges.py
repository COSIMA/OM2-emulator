"""each cell's spread of ACCESS-OM2 over the training years: the largest less the smallest z (departure from the seasonal normal), every 2nd day of 1970-2003, of heat, salt, SST, SSS, u, v, eta
-> native/ugrid/cell_range_v7.pt, "range" (7, N): the large-error loss's threshold. No two days of ACCESS-OM2's record differ by more, so an error beyond it is no weather"""
import os, time, numpy as np, torch
os.environ["MODE"] = "eval"; import full, fast; nat = full.nat; L = lambda p: torch.load(p, map_location="cpu", weights_only=False, mmap=True)
N = nat.Normalisation(L(nat.NATIVE_CACHE / "normalisation.pt")); u = L(nat.NATIVE_CACHE / "ugrid" / "normalisation_u.pt"); eta = fast.EtaNorm("cpu")
N.state_mean[:, 4:6] = u["state_mean"].double(); N.state_var[:, 4:6] = u["state_var"].double(); N.state_std_floor[4:6] = u["state_std_floor"].double()
lo = hi = None; t0 = time.time()
for y in range(1970, 2004):
    D, E = L(nat.NATIVE_CACHE / "ugrid" / f"trainu_{y}.pt")["daily"], L(nat.NATIVE_CACHE / "ugrid" / f"eta_{y}.pt")["daily"]; d0 = nat.year_start_step(y) // nat.STEPS_PER_DAY
    for i in range(0, D.shape[0] - 8, 16):
        k = torch.arange(i, min(i + 16, D.shape[0]), 2); st = (d0 + k) * nat.STEPS_PER_DAY + nat.STEPS_PER_DAY // 2 - 1; m, s = N.state(st); em, es = eta.stats(st)
        z = torch.cat([(D[k].double() - m) / s, ((E[k].double().reshape(len(k), -1) - em) / es)[:, None]], 1).float(); a, b = z.amin(0), z.amax(0); lo = a if lo is None else torch.minimum(lo, a); hi = b if hi is None else torch.maximum(hi, b)
    print(y, f"{time.time() - t0:.0f} s", flush=True)
r = hi - lo; torch.save({"range": r, "lo": lo, "hi": hi}, nat.NATIVE_CACHE / "ugrid" / "cell_range_v7.pt"); print("range percentiles 1 50 99 100:", [[round(float(q), 1) for q in np.percentile(r[v].numpy(), (1, 50, 99, 100))] for v in range(7)])
