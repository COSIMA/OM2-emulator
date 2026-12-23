"""surface salinity under ice (ice > 0.5): per cell, the depth h the salt and fresh water are mixed over and the rate k at which the surface goes back to its normal, dS' = x' / h - k S' by day (S' the departure from the seasonal normal, x' the salt and dilution flux's),
fitted on 1975, 80, 85, 90; then the formula alone, 40 days from ACCESS-OM2's SSS in 1999, against the one in use (h of the open-water temperature fit, k = 0) -> native/salt_under_ice.pt"""
import os, sys, time, numpy as np, torch
R = "/scratch/pawsey0364/txs156/OM2-emulator/"; sys.path.insert(0, R + "research/joint_v7"); os.chdir(R + "research/joint_v7"); os.environ["MODE"] = "eval"
import full; nat = full.nat; L = lambda p, **k: torch.load(p, map_location="cpu", weights_only=False, **k); t0 = time.time()
N = nat.Normalisation(L(nat.NATIVE_CACHE / "normalisation.pt")); H = L(nat.SURFACE_DEPTH_PATH)["h"].double().clamp(*nat.SURFACE_DEPTH_RANGE); tm = np.flatnonzero(np.load("vbound/tmask.npy").ravel()); row = torch.from_numpy(tm // 360)
def year(y):
    """by day: S' at the day's first step's start, at the next day's, the day's mean x' (kg/m2/s psu), ice, SSS normal"""
    d = L(R + f"native/year_{y}.pt", mmap=True); n = d["state"].shape[0] // 16; S0, X, A, Sn = [], [], [], []; first = nat.year_start_step(y)
    for k in range(n):
        s = slice(16 * k, 16 * k + 16); st = first + torch.arange(16 * k, 16 * k + 16); m = N.state(st)[0][:, 3]; F = (d["coupled"][s].double() + d["rest"][s].double()); Fm = N.flux(st).double(); S = d["state"][s, 3].double()
        S0.append((S - m)[-1].float()); Sn.append(m[-1].float()); X.append(((F[:, 4] - Fm[:, 4]) - (S * F[:, 1] - m * Fm[:, 1])).mean(0).float()); A.append(d["aice"][s].float().mean(0))
    print(y, f"{time.time() - t0:.0f} s", flush=True); return torch.stack(S0), torch.stack(X), torch.stack(A), torch.stack(Sn)      # S' at each day's end
D = 86400 / nat.RHO0; acc = torch.zeros(5, len(tm), dtype=torch.float64); cnt = torch.zeros(len(tm))
for y in (1975, 1980, 1985, 1990):
    S, X, A, _ = (q.double() for q in year(y)); w = (A[1:] > .5).double(); a, b, c = D * X[1:], S[:-1], S[1:] - S[:-1]; acc += torch.stack([(w * a * a).sum(0), (w * a * b).sum(0), (w * b * b).sum(0), (w * a * c).sum(0), (w * b * c).sum(0)]); cnt += w.sum(0)
aa, ab, bb, ac, bc = acc; det = aa * bb - ab ** 2; p = (ac * bb - bc * ab) / det; q = (bc * aa - ac * ab) / det        # dS' = p a + q b
ok = (cnt > 60) & (p > 1 / 500) & (p < 1 / 5) & (q < 0) & (q > -1); print(f"cells with over 60 days of ice: {int((cnt > 60).sum())}; good fits {int(ok.sum())}")
h, k = 1 / p, -q
S, X, A, Sn = (z.double() for z in year(1999)); E = {m: [] for m in ("normal", "in use", "fitted h", "fitted h, k")}; ice = []
for d0 in range(5, 320, 25):
    s = {m: S[d0].clone() for m in E}; s["normal"] *= 0; on = (A[d0:d0 + 41].amin(0) > .5) & ok
    for d in range(d0 + 1, d0 + 41):
        a = D * X[d]; u = H[min(11, int(d / 30.44))]
        s["in use"] = s["in use"] + a / u; s["fitted h"] = s["fitted h"] + a / h; s["fitted h, k"] = s["fitted h, k"] + a / h - k * s["fitted h, k"]
    [E[m].append((s[m] - S[d0 + 40])[on].abs()) for m in E]; ice.append(row[on])
ice = torch.cat(ice); ant = ice < 100
for nme, sel in (("Southern", ant), ("Arctic", ~ant)):
    for m in E: e = torch.cat(E[m])[sel]; print(f"{nme:9s}{m:13s} |error| day 40, psu: median {float(e.median()):.3f}, mean {float(e.mean()):.3f}, 95% {float(np.percentile(e, 95)):.2f}, 99% {float(np.percentile(e, 99)):.2f}, largest {float(e.max()):.1f}")
for nme, sel in (("Southern", (row < 100) & ok), ("Arctic", (row >= 100) & ok)): print(nme, "h m 5/50/95%:", np.percentile(h[sel], (5, 50, 95)).round(0), "in use", np.percentile(H.median(0).values[sel], (5, 50, 95)).round(0), "| pull back in days 5/50/95%:", np.percentile(1 / k[sel], (5, 50, 95)).round(1))
for j, i in ((13, 85), (11, 84), (12, 84), (3, 94)): g = int(np.flatnonzero(tm == j * 360 + i)[0]); print((j, i), f"ok {bool(ok[g])} h {float(h[g]):.0f} m (in use {float(H[:, g].median()):.0f}), pull back {float(1 / k[g]):.0f} days")
torch.save({"h": h, "k": k, "ok": ok, "days": cnt}, R + "native/salt_under_ice.pt")
