"""the surface salinity formula alone (no network) at the Congo's mouth in the window from 1999-07-05, and the river water there by year against the 1970-1980 climatology"""
import os, sys, numpy as np, torch
R = "/scratch/pawsey0364/txs156/OM2-emulator/"; sys.path.insert(0, R + "research/joint_v6"); os.chdir(R + "research/joint_v6"); os.environ["MODE"] = "eval"
import full; nat = full.nat; L = lambda p, **k: torch.load(p, map_location="cpu", weights_only=False, **k)
N = nat.Normalisation(L(nat.NATIVE_CACHE / "normalisation.pt")); tm = np.load("vbound/tmask.npy").astype(bool); c = np.flatnonzero(tm.ravel()); at = {int(q): k for k, q in enumerate(c)}
H = L(nat.SURFACE_DEPTH_PATH); H = H if hasattr(H, "shape") else next(v for v in H.values() if hasattr(v, "shape")); print("surface depth", tuple(H.shape), "clamped to", nat.SURFACE_DEPTH_RANGE)
day0 = lambda d: int((np.datetime64(d) - np.datetime64("1970-01-01")).astype(int)); n = nat.STEPS_PER_DAY
near = [(j, i) for j in range(115, 120) for i in range(289, 294) if j * 360 + i in at]
print("river water F (mg/m2/s): July-August mean by cell, climatology 1970-80, then years")
T = {y: L(R + f"native/train_{y}.pt", mmap=True)["rest"] for y in (1975, 1980, 1985, 1990, 1995, 1999, 2003)}
def clim(a, b): return N.flux(torch.arange(day0(a) * n, day0(b) * n, n))[:, 1].mean(0).numpy()
cl = clim("1975-07-01", "1975-09-01")
for j, i in near:
    k = at[j * 360 + i]; v = [float(T[y][181 * n:243 * n:8, 1, k].mean()) * 1e6 for y in T]
    if max(abs(cl[k] * 1e6), *map(abs, v)) > 100: print(f"  ({j},{i}) clim {cl[k] * 1e6:8.0f} | " + " ".join(f"{y}:{q:7.0f}" for y, q in zip(T, v)))
k = at[117 * 360 + 292]; a = day0("1999-07-05"); s0 = (a - day0("1999-01-01")) * n; st = torch.arange(a * n, (a + 40) * n)
F = T[1999][s0:s0 + 40 * n, 1, k].double().numpy(); Fm = N.flux(st)[:, 1, k].numpy(); Sm = N.state(st)[0][:, 3, k].numpy()
h = np.array([H[((int(x) / n) % 365.2425) // (365.2425 / 12) if False else int(((int(x) / n) % 365.2425) / (365.2425 / 12)), k] for x in st]).clip(*nat.SURFACE_DEPTH_RANGE)
A = L(R + "native/ugrid/trainu_1999.pt", mmap=True)["daily"][:, 3, k].numpy(); d = a - day0("1999-01-01")
S = float(A[d]); out = []
for q in range(40 * n):
    S += (Sm[q] - Sm[q - 1] if q else 0) - 5400 * (S * F[q] - Sm[q] * Fm[q]) / (1035 * h[q])
    if q % n == n - 1: out.append(S)
print(f"window: F {F.mean() * 1e6:.0f}, climatology {Fm.mean() * 1e6:.0f} mg/m2/s; seasonal-mean SSS {Sm.mean():.1f}; h {h.mean():.1f} m; the formula's resting salinity S_mean F_mean / F = {(Sm * Fm).mean() / F.mean():.0f}")
print("SSS by day, formula alone:", {q: round(out[q - 1], 1) for q in (1, 5, 10, 18, 26, 36, 40)}, "| ACCESS", {q: round(float(A[d + q - 1]), 1) for q in (1, 5, 10, 18, 26, 36, 40)})
# everywhere: cells whose river/rain water falls so far below the climatology that the resting salinity passes 45
bad = []
for y in T:
    q0 = day0(f"{y}-07-15") * n; f = T[y][195 * n:235 * n:16, 1].double().mean(0).numpy(); fm = N.flux(torch.arange(q0, q0 + 40 * n, 16))[:, 1].mean(0).numpy(); sm = N.state(torch.tensor([q0 + 20 * n]))[0][0, 3].numpy()
    hh = H[7].double().numpy().clip(*nat.SURFACE_DEPTH_RANGE) if hasattr(H[7], "double") else H[7]; rate = 86400 * (sm * fm - sm * f) / (1035 * hh); bad.append(rate)
    print(y, "July-August: cells the water term alone pushes by more than 0.1 / 0.5 psu a day:", int((rate > .1).sum()), int((rate > .5).sum()), "saltier;", int((rate < -.1).sum()), int((rate < -.5).sum()), "fresher")
print("largest push, 1999 (cell, psu/day):", [(int(c[q] // 360), int(c[q] % 360), round(float(bad[5][q]), 2)) for q in np.argsort(-bad[5])[:10]])
