"""each cell's standard deviation of ACCESS-OM2 over the training years (2026-12-18): z (departure from the seasonal normal),
every 2nd day of 1970-2003, as ranges.py, of heat, salt, SST, SSS, u, v, eta. The large-error loss's tolerance becomes
k x std, k per variable so that the median cell keeps its old tolerance (its range): the cells where the range was
the 1-unit floor (Torres Strait's currents: ACCESS-OM2 near still, 0.51 m/s let through) or one freak day's, tighten
-> native/ugrid/cell_std_v10.pt: "std", "k", "limit" (7, N) = (k std).clamp_min(0.01)"""
import os, time, numpy as np, torch
os.environ["MODE"] = "eval"; import full, fast; nat = full.nat; L = lambda p: torch.load(p, map_location="cpu", weights_only=False, mmap=True)
N = nat.Normalisation(L(nat.NATIVE_CACHE / "normalisation.pt")); u = L(nat.NATIVE_CACHE / "ugrid" / "normalisation_u.pt"); eta = fast.EtaNorm("cpu")
N.state_mean[:, 4:6] = u["state_mean"].double(); N.state_var[:, 4:6] = u["state_var"].double(); N.state_std_floor[4:6] = u["state_std_floor"].double()
s1 = s2 = None; n = 0; t0 = time.time()
for y in range(1970, 2004):
    D, E = L(nat.NATIVE_CACHE / "ugrid" / f"trainu_{y}.pt")["daily"], L(nat.NATIVE_CACHE / "ugrid" / f"eta_{y}.pt")["daily"]; d0 = nat.year_start_step(y) // nat.STEPS_PER_DAY
    for i in range(0, D.shape[0] - 8, 16):
        k = torch.arange(i, min(i + 16, D.shape[0]), 2); st = (d0 + k) * nat.STEPS_PER_DAY + nat.STEPS_PER_DAY // 2 - 1; m, s = N.state(st); em, es = eta.stats(st)
        z = torch.cat([(D[k].double() - m) / s, ((E[k].double().reshape(len(k), -1) - em) / es)[:, None]], 1)
        a, b = z.sum(0), (z * z).sum(0); s1 = a if s1 is None else s1 + a; s2 = b if s2 is None else s2 + b; n += len(k)
    print(y, f"{time.time() - t0:.0f} s", flush=True)
mean = s1 / n; std = (s2 / n - mean ** 2).clamp_min(0).sqrt().float()
rng = L(nat.NATIVE_CACHE / "ugrid" / "cell_range_v7.pt")["range"].float()
old = rng.clamp_min(1.0)                                                  # the tolerance until now
k = (old.median(1).values / std.median(1).values)[:, None]
limit = (k * std).clamp_min(0.01)
names = "heat salt SST SSS u v eta".split()
for v in range(7):
    r = limit[v] / old[v]
    print(f"{names[v]}: k {float(k[v]):.2f}; tolerance new/old percentiles 1 10 50 90 99: {[round(float(q), 3) for q in np.percentile(r.numpy(), (1, 10, 50, 90, 99))]}; cells tighter than half: {int((r < 0.5).sum())}", flush=True)
tm = np.flatnonzero(np.load("vbound/tmask.npy").ravel()); W = 360
for v in (4, 5, 2):
    r = limit[v] / old[v]; o = torch.argsort(r)[:8]
    print(f"{names[v]} most tightened: " + "; ".join(f"({tm[q] // W},{tm[q] % W}) {float(old[v, q]):.2f}->{float(limit[v, q]):.3f}" for q in o.tolist()), flush=True)
torch.save({"std": std, "k": k, "limit": limit}, nat.NATIVE_CACHE / "ugrid" / "cell_std_v10.pt"); print("saved", flush=True)
