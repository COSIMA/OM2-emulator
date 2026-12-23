"""One pass over ACCESS-OM2's 1.5-h states 1970-1980 (year_YYYY.pt): per cell and calendar month
  - SST and SSS minimum and maximum (the range limit)
  - regression sums of the step change of SST on the step's heat flux, and of SSS on its salt flux, open water only
    (aice < 0.15): the effective depth h = dt / (rho c_p slope) and h_S = dt / (rho slope_S)
Saves surface_stats.pt."""
import os, sys
import numpy as np, torch
YEARS = [int(sys.argv[1])] if len(sys.argv) > 1 else range(1970, 1981)
OUT = "/scratch/pawsey0364/txs156/OM2-emulator/research/ice_limit/"
N = 69809
mn = np.full((12, 2, N), np.inf); mx = np.full((12, 2, N), -np.inf)
acc = {k: np.zeros((2, 12, N)) for k in ("n", "x", "y", "xx", "xy", "yy")}     # [0] SST~heat flux, [1] SSS~salt flux
for y in (YEARS if len(sys.argv) > 1 else []):
    d = torch.load(f"/scratch/pawsey0364/txs156/OM2-emulator/native/year_{y}.pt", weights_only=False, mmap=True)
    S = d["aice"].shape[0]; first = int(d["first_step"])
    month = ((np.datetime64("1970-01-01") + (first + np.arange(S)) // 16).astype("datetime64[M]").astype(int)) % 12
    prev = d["start"][2:4].numpy()                                            # the state before the year's first step
    for a in range(0, S, 292):
        st = d["state"][a:a + 292, 2:4].numpy()                               # (n, 2, N) SST, SSS
        fl = d["coupled"][a:a + 292][:, [0, 4]].double().numpy()              # heat W/m2, salt psu kg/m2/s
        ai = d["aice"][a:a + 292].double().numpy()
        before = np.concatenate([prev[None], st[:-1]])
        dx = st - before; prev = st[-1]
        for m in np.unique(month[a:a + 292]):
            sel = month[a:a + 292] == m
            mn[m] = np.minimum(mn[m], st[sel].min(0)); mx[m] = np.maximum(mx[m], st[sel].max(0))
            open_ = (ai[sel] < 0.15)[:, None, :]                              # (n, 1, N)
            X, Y = fl[sel] * open_, dx[sel] * open_
            acc["n"][:, m] += open_.sum(0)
            acc["x"][:, m] += X.sum(0).swapaxes(0, 0); acc["y"][:, m] += Y.sum(0)
            acc["xx"][:, m] += (X * X).sum(0); acc["xy"][:, m] += (X * Y).sum(0); acc["yy"][:, m] += (Y * Y).sum(0)
    print(y, "done", flush=True)
if len(sys.argv) > 1:
    torch.save({"min": mn, "max": mx, **acc}, OUT + f"surface_stats_{YEARS[0]}.pt"); sys.exit(0)
# combine the per-year parts
parts = [torch.load(OUT + f"surface_stats_{y}.pt", weights_only=False) for y in range(1970, 1981)]
mn = np.min([q["min"] for q in parts], 0); mx = np.max([q["max"] for q in parts], 0)
acc = {k: sum(q[k] for q in parts) for k in acc}
YEARS = range(1970, 1981)
torch.save({"min": mn, "max": mx, **acc, "years": list(YEARS)}, "/scratch/pawsey0364/txs156/OM2-emulator/research/ice_limit/surface_stats.pt")
# the effective depths
n = acc["n"]; cov = acc["xy"] / n - acc["x"] * acc["y"] / n ** 2; var = acc["xx"] / n - (acc["x"] / n) ** 2
vary = acc["yy"] / n - (acc["y"] / n) ** 2
slope = cov / var; r2 = cov ** 2 / (var * vary)
h = 5400 / (1025 * 3990 * slope[0]); hs = 5400 / (1025 * slope[1])
for name, hh, k in (("h (heat)", h, 0), ("h_S (salt)", hs, 1)):
    ok = np.isfinite(hh) & (n[k] > 100)
    print(f"\n{name}: cell-months with fits {ok.sum()} of {ok.size}; negative slope {(hh[ok] < 0).mean():.1%}; "
          f"r2 median {np.nanmedian(r2[k][ok]):.2f}")
    pos = hh[ok & (hh > 0)]
    print("  positive h quantiles (m): " + " ".join(f"p{q:g} {np.quantile(pos, q / 100):.0f}" for q in (5, 25, 50, 75, 95)))
    print(f"  within 10-500 m: {((hh[ok] >= 10) & (hh[ok] <= 500)).mean():.1%}")
