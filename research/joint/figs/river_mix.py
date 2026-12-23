"""v7's river-mouth mixing against v6's fixed supply: the surface salinity formula alone (no network), 40 days from ACCESS-OM2's SSS, at every river cell, from 4 dates in each of 7 years; the error against ACCESS-OM2 on day 40"""
import os, sys, numpy as np, torch
R = "/scratch/pawsey0364/txs156/OM2-emulator/"; sys.path.insert(0, R + "research/joint_v7"); os.chdir(R + "research/joint_v7"); os.environ["MODE"] = "eval"
import full, netCDF4; nat = full.nat; L = lambda p, **k: torch.load(p, map_location="cpu", weights_only=False, **k)
N = nat.Normalisation(L(nat.NATIVE_CACHE / "normalisation.pt")); tm = np.flatnonzero(np.load("vbound/tmask.npy").ravel())
H = L(nat.SURFACE_DEPTH_PATH); H = torch.as_tensor(H if hasattr(H, "shape") else next(v for v in H.values() if hasattr(v, "shape"))).double().clamp(*nat.SURFACE_DEPTH_RANGE)
with netCDF4.Dataset(R + "rerun_step/output000/ocean/ocean_grid.nc") as g: ht = torch.from_numpy(np.asarray(g["ht"][:].filled(0), dtype=np.float64).ravel()[tm])
n = nat.STEPS_PER_DAY; year = torch.arange(0, 365 * n, 5 * n); riv = torch.nonzero(N.flux(year)[:, 1].mean(0) > 5e-4)[:, 0]; print("river cells", len(riv)); cg = int(np.flatnonzero(tm == 117 * 360 + 292)[0]); ic = int(torch.nonzero(riv == cg)[0, 0])
E = {m: [] for m in ("none", "fixed (v6)", "mixing (v7)")}; tags = []
for y in (1975, 1980, 1985, 1990, 1995, 1999, 2003):
    F_all = L(R + f"native/train_{y}.pt", mmap=True)["rest"]; A = L(R + f"native/ugrid/trainu_{y}.pt", mmap=True)["daily"]; y0 = nat.year_start_step(y)
    for d in (9, 99, 185, 279):
        st = y0 + torch.arange(d * n, (d + 40) * n); F = F_all[d * n:(d + 40) * n, 1][:, riv].double(); Fm = N.flux(st)[:, 1][:, riv].double(); M = N.state(st)[0]; Sm, C = M[:, 3][:, riv].double(), M[:, 1][:, riv].double()
        below = C / (nat.RHO0 * ht[riv]); a = A[d][3][riv].double(); s = {"fixed (v6)": a.clone(), "mixing (v7)": a.clone()}
        for q in range(40 * n):
            h = H[min(11, int((d + q / n) / 30.44)), riv]
            for m in s:
                x = s[m] + (Sm[q] - Sm[q - 1] if q else 0); x = x - nat.STEP_SECONDS * (x * F[q] - Sm[q] * Fm[q]) / (nat.RHO0 * h)
                if m.startswith("mix"):
                    k = nat.STEP_SECONDS * Fm[q].clamp_min(0) * Sm[q] / (below[q] - Sm[q]).clamp_min(1.0) / (nat.RHO0 * h); x = (x + k * Sm[q]) / (1 + k)
                s[m] = x
        t = A[d + 39][3][riv].double(); E["none"].append(a + Sm[-1] - Sm[0] - t); [E[m].append(s[m] - t) for m in s]; tags.append((y, d))
        if (y, d) == (1999, 185): print("Congo, day 40 from 1999-07-05: ACCESS", round(float(t[ic]), 1), {m: round(float(s[m][ic]), 1) for m in s}, "column mean below", round(float(below[-1, ic]), 1))
for m, e in E.items():
    e = torch.stack(e).abs(); print(f"{m:12s} |error| on day 40, psu: median {float(e.median()):.2f}, 95% {float(e.flatten().quantile(.95)):.2f}, 99% {float(e.flatten().quantile(.99)):.2f}, largest {float(e.max()):.1f}; Congo mean {float(e[:, ic].mean()):.1f} largest {float(e[:, ic].max()):.1f}")
w = torch.stack(E["mixing (v7)"]).abs(); v, i = w.flatten().topk(8); print("v7's worst:", [(tags[int(q) // len(riv)], (int(tm[riv[int(q) % len(riv)]]) // 360, int(tm[riv[int(q) % len(riv)]]) % 360), round(float(x), 1)) for x, q in zip(v, i)])
