"""the surface's response to its fluxes by day, in ice (ice > .5) and open water, for salinity and temperature: dX' = x' / h - k X' per cell (X' the departure from the seasonal normal), fitted on 1975, 80, 85, 90;
tested alone, 40 days from ACCESS-OM2 in 1999, all cells, blended by the day's ice: 1/h = (1 - a) / h_open + a / h_ice, against the formula in use -> native/surface_mixing_v7.pt"""
import os, sys, time, numpy as np, torch
R = "/scratch/pawsey0364/txs156/OM2-emulator/"; sys.path.insert(0, R + "research/joint_v7"); os.chdir(R + "research/joint_v7"); os.environ["MODE"] = "eval"
import full, fast; nat = full.nat; L = lambda p, **k: torch.load(p, map_location="cpu", weights_only=False, **k); t0 = time.time()
N = nat.Normalisation(L(nat.NATIVE_CACHE / "normalisation.pt")); H = L(nat.SURFACE_DEPTH_PATH)["h"].double().clamp(*nat.SURFACE_DEPTH_RANGE); tm = np.flatnonzero(np.load("vbound/tmask.npy").ravel()); row = torch.from_numpy(tm // 360)
def year(y):
    p = R + f"native/surface_days_{y}.pt"
    if os.path.exists(p): return L(p)
    d = L(R + f"native/year_{y}.pt", mmap=True); n = d["state"].shape[0] // 16; o = {k: [] for k in ("S", "T", "xS", "xT", "A")}; first = nat.year_start_step(y)
    for k in range(n):
        s = slice(16 * k, 16 * k + 16); st = first + torch.arange(16 * k, 16 * k + 16); m = N.state(st)[0]; F = d["coupled"][s].double() + d["rest"][s].double(); Fm = N.flux(st).double(); T, S = d["state"][s, 2].double(), d["state"][s, 3].double(); mT, mS = m[:, 2], m[:, 3]
        o["S"].append((S - mS)[-1].float()); o["T"].append((T - mT)[-1].float()); o["A"].append(d["aice"][s].float().mean(0))
        o["xS"].append(((F[:, 4] - Fm[:, 4]) - (S * F[:, 1] - mS * Fm[:, 1])).mean(0).float()); o["xT"].append(((F[:, 0] - Fm[:, 0]) / nat.CP0 - (T * F[:, 1] - mT * Fm[:, 1])).mean(0).float())
    o = {k: torch.stack(v) for k, v in o.items()}; torch.save(o, p); print(y, f"{time.time() - t0:.0f} s", flush=True); return o
D = 86400 / nat.RHO0; acc = {(v, w): torch.zeros(6, len(tm), dtype=torch.float64) for v in "ST" for w in ("ice", "open")}
for y in (1975, 1980, 1985, 1990):
    o = year(y); A = o["A"][1:]
    for v, w in acc:
        X = o[v].double(); a, b, c = D * o["x" + v][1:].double(), X[:-1], X[1:] - X[:-1]; s = ((A > .5) if w == "ice" else (A < .15)).double(); acc[v, w] += torch.stack([(s * a * a).sum(0), (s * a * b).sum(0), (s * b * b).sum(0), (s * a * c).sum(0), (s * b * c).sum(0), s.sum(0)])
out = {}
for (v, w), (aa, ab, bb, ac, bc, n) in acc.items():
    det = (aa * bb - ab ** 2).clamp_min(1e-30); p, q = (ac * bb - bc * ab) / det, (bc * aa - ac * ab) / det; few = n < 60
    r = torch.where(few, 1 / H.median(0).values, p).clamp(1 / 500, 1 / 5); k = torch.where(few, torch.zeros_like(q), -q).clamp(0, 1); out[v, w] = (r, k)
    print(v, w, f"cells fitted {int((~few).sum())}, h m 5/50/95% {np.percentile((1 / r)[~few], (5, 50, 95)).round(0)} (in use {np.percentile(H.median(0).values[~few], (5, 50, 95)).round(0)}), pull back days {np.percentile((1 / k.clamp_min(1e-4))[~few], (5, 50, 95)).round(0)}; at the 500 m bound {int((p[~few] <= 1 / 500).sum())}")
o = year(1999); A = o["A"].double()
for v in "ST":
    X = o[v].double(); x = D * o["x" + v].double(); E = {}; w = []
    for d0 in range(5, 320, 25):
        s = {m: X[d0].clone() for m in ("normal", "in use", "fit in ice only", "fit everywhere")}; s["normal"] *= 0
        for d in range(d0 + 1, d0 + 41):
            u = 1 / H[min(11, int(d / 30.44))]; a = A[d].clamp(0, 1); (ri, ki), (ro, ko) = out[v, "ice"], out[v, "open"]
            s["in use"] = s["in use"] + x[d] * u; q = s["fit in ice only"]; s["fit in ice only"] = q + x[d] * ((1 - a) * u + a * ri) - a * ki * q; q = s["fit everywhere"]; s["fit everywhere"] = q + x[d] * ((1 - a) * ro + a * ri) - ((1 - a) * ko + a * ki) * q
        [E.setdefault(m, []).append((s[m] - X[d0 + 40]).abs()) for m in s]; m40 = A[d0:d0 + 41].mean(0); w.append(m40)
    w = torch.cat(w); rw = row.repeat(len(E["normal"]))
    for nme, sel in (("ice > .5, Southern", (w > .5) & (rw < 100)), ("ice > .5, Arctic", (w > .5) & (rw >= 100)), ("ice .01-.5", (w > .01) & (w <= .5)), ("open water", w <= .01)):
        for m in E: e = torch.cat(E[m])[sel].numpy(); print(f"{'SSS' if v == 'S' else 'SST'} {nme:19s}{m:16s} |error| day 40: mean {e.mean():.3f}, 95% {np.percentile(e, 95):.2f}, 99% {np.percentile(e, 99):.2f}, largest {e.max():.1f}")
for j, i in ((13, 85), (11, 84), (12, 84), (3, 94), (272, 344), (117, 292)): g = int(np.flatnonzero(tm == j * 360 + i)[0]); print((j, i), {f"{v} {w}": (round(float(1 / out[v, w][0][g])), round(float(1 / out[v, w][1][g].clamp_min(1e-4)))) for v, w in out}, f"in use {float(H[:, g].median()):.0f} m")
torch.save({f"{v}_{w}_{n}": q.float() for (v, w), z in out.items() for n, q in zip(("rate", "pull"), z)}, R + "native/surface_mixing_v7.pt")
