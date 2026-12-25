"""The surface-current balance's parameters by latitude band and calendar month, from ACCESS-OM2: in each band and month the
daily surface current (usurf, vsurf at MOM's corners) fitted as a * geostrophic (from sea_level) + c * tau / (rho f) (the
Ekman part: c = complex, 1/|c| the Ekman depth, arg c its turning). Reads only the fields it needs; files in parallel.
Writes balance_table.pt: a (12, NB), c (12, NB) complex, band edges, R2 per band and month; smoothed over 3 bands.
Arguments: ACCESS output folders (each 3 months), read from DATA_ROOT (default rerun_step) if there."""
import os, sys, glob, datetime, numpy as np, netCDF4 as nc, torch
from multiprocessing import Pool
R0 = "/scratch/pawsey0364/txs156/OM2-emulator/rerun_step/"
g = nc.Dataset(R0 + "output000/ocean/ocean_grid.nc"); F = lambda k: np.ma.filled(g[k][:], 0).astype(np.float64).squeeze()
dxu, dyu, kmu, kmt, lat, au = F("dxu"), F("dyu"), F("kmu"), F("kmt"), F("geolat_c"), F("area_u")
f = 2 * 7.2921e-5 * np.sin(np.deg2rad(lat)); G, RHO = 9.8, 1035.0
E = lambda a: np.roll(a, -1, -1); N = lambda a: np.concatenate([a[..., 1:, :], a[..., -1:, :]], -2)
wet = (kmu > 0) & (kmt > 0) & (E(kmt) > 0) & (N(kmt) > 0) & (N(E(kmt)) > 0); wet[-1] = False
EDGES = np.arange(-80, 92, 4.0); NB = len(EDGES) - 1


def root(folder):
    loc = os.environ.get("DATA_ROOT", "") + folder
    return (loc if os.path.isdir(loc) else R0 + folder) + "/ocean/"


def read_flux(p):
    """one month's step file -> {day: (tau_x, tau_y)} daily means at the corners"""
    s = nc.Dataset(p); ts = nc.num2date(s["time"][:], s["time"].units, s["time"].calendar)
    days = [(q - datetime.timedelta(seconds=1)).strftime("%Y-%m-%d") for q in ts]
    X, Y = np.ma.filled(s["tau_x"][:], 0), np.ma.filled(s["tau_y"][:], 0)
    out = {}
    for k, d in enumerate(days):
        a = out.setdefault(d, [0, 0, 0]); a[0] = a[0] + X[k]; a[1] = a[1] + Y[k]; a[2] += 1
    print(os.path.basename(p), "read", flush=True)
    return {d: (a[0] / a[2], a[1] / a[2]) for d, a in out.items() if a[2] >= 15}


def read_daily(folder):
    d = nc.Dataset(root(folder) + "ocean_daily.nc"); t = nc.num2date(d["time"][:], d["time"].units, d["time"].calendar)
    u, v, eta = (np.ma.filled(d[k][:], 0).astype(np.float64) for k in ("usurf", "vsurf", "sea_level"))
    print(folder, "daily read", flush=True)
    return {q.strftime("%Y-%m-%d"): (u[i], v[i], eta[i]) for i, q in enumerate(t)}


def sums(folder):
    """one 3-month folder -> {(month, band): [A, B, yy, n]}, the weighted normal equations of obs = a geo + c ek"""
    tau = {}
    for p in sorted(glob.glob(root(folder) + "ocean_step_flux__*.nc")):
        tau.update(read_flux(p))
    day = read_daily(folder)
    fs = np.where(np.abs(lat) >= 3, f, np.nan); acc = {}
    for d, (u, v, eta) in day.items():
        if d not in tau:
            continue
        tx, ty = tau[d]; m = int(d[5:7]) - 1
        dex = 0.5 * ((E(eta) - eta) + (N(E(eta)) - N(eta))) / np.maximum(dxu, 1)
        dey = 0.5 * ((N(eta) - eta) + (N(E(eta)) - E(eta))) / np.maximum(dyu, 1)
        geo = (-G / fs * dey) + 1j * (G / fs * dex); ek = (tx + 1j * ty) / (RHO * fs); obs = u + 1j * v
        for b in range(NB):
            sel = wet & (lat >= EDGES[b]) & (lat < EDGES[b + 1]) & np.isfinite(geo) & np.isfinite(ek)
            if sel.sum() < 50:
                continue
            w = au[sel]; X = np.stack([geo[sel], ek[sel]], 1); y = obs[sel]
            s = acc.setdefault((m, b), [np.zeros((2, 2), complex), np.zeros(2, complex), 0.0, 0.0])
            s[0] += (X.conj().T * w) @ X; s[1] += (X.conj().T * w) @ y; s[2] += (w * np.abs(y) ** 2).sum(); s[3] += 1
    print(folder, "fitted", len(day), "days", flush=True)
    return acc


if __name__ == "__main__":
    folders = sys.argv[1:]
    acc = {}
    with Pool(int(os.environ.get("WORKERS", "16"))) as pool:
        for part in pool.imap_unordered(sums, folders):
            for k, (A, B, yy, n) in part.items():
                s = acc.setdefault(k, [0, 0, 0.0, 0.0]); s[0] = s[0] + A; s[1] = s[1] + B; s[2] += yy; s[3] += n
    a = np.full((12, NB), np.nan, complex); c = np.full((12, NB), np.nan, complex); r2 = np.full((12, NB), np.nan)
    for (m, b), (A, B, yy, n) in acc.items():
        x = np.linalg.solve(A + 1e-30 * np.eye(2), B); a[m, b], c[m, b] = x
        r2[m, b] = 1 - (yy - 2 * np.real(np.conj(x) @ B) + np.real(np.conj(x) @ A @ x)) / yy
    have = sorted({m for m, _ in acc}); print("months fitted:", [h + 1 for h in have])
    for arr in (a, c):           # fill missing months from the nearest fitted month (cyclic), then smooth over 3 bands
        for m in range(12):
            if m not in have:
                near = min(have, key=lambda h: min(abs(h - m), 12 - abs(h - m))); arr[m] = arr[near]
        k = np.array([0.25, 0.5, 0.25])
        for m in range(12):
            x = arr[m]; ok = np.isfinite(x); xs = np.where(ok, x, 0)
            arr[m] = np.where(ok, np.convolve(xs, k, "same") / np.maximum(np.convolve(ok * 1.0, k, "same"), 1e-9), np.nan)
    for m in have:
        row = " ".join(f"{(EDGES[b] + EDGES[b + 1]) / 2:+.0f}:{r2[m, b]:.2f}/{1 / abs(c[m, b]):.0f}m/{np.degrees(np.angle(c[m, b])):+.0f}/{abs(a[m, b]):.2f}" for b in range(0, NB, 3) if np.isfinite(r2[m, b]))
        print(f"month {m + 1:2d} (band: R2/Ekman depth/angle/geo factor) {row}", flush=True)
    torch.save({"a": torch.tensor(a), "c": torch.tensor(c), "edges": torch.tensor(EDGES), "r2": torch.tensor(r2), "months": have},
               os.environ.get("OUT", "/scratch/pawsey0364/txs156/OM2-emulator/research/joint_v16e/balance_table.pt"))
    print("SAVED")
