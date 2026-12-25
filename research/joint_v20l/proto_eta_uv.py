"""v11 step 2 (2026-12-20): v11's pool runs now end only by sea level or currents running away (no tracer runaways).
Would ACCESS-OM2 itself obey neighbourhood bounds on those? From its 1.5-h snapshots (Jan and Jul 1970, 2 days each):
  eta: the new value within the old range over the cell and its 4 (8) neighbours; the excess in m
  speed: |u_new| within the fastest old speed over the cell and its 4 (8) neighbours (S0), plus dt |tau| / (rho0 dz1) (S1)
by depth class"""
import numpy as np, netCDF4
R = "/scratch/pawsey0364/txs156/OM2-emulator/rerun_step/"; RHO0, DT, DZ1 = 1035.0, 5400.0, 2.3035
with netCDF4.Dataset(R + "output000/ocean/ocean_grid.nc") as g:
    ht = g["ht"][:].filled(0).astype(float); hu = g["hu"][:].filled(0).astype(float)
wet, wetu = ht > 0, hu > 0; wet[-1] = wetu[-1] = False
f = lambda ds, k, s: ds[k][s].filled(0).astype(float)
def shifts(a, eight=False):
    out = [a, np.roll(a, 1, 1), np.roll(a, -1, 1), np.vstack([a[:1], a[:-1]]), np.vstack([a[1:], a[-1:]])]
    if eight: out += [np.roll(out[3], 1, 1), np.roll(out[3], -1, 1), np.roll(out[4], 1, 1), np.roll(out[4], -1, 1)]
    return out
def rng(a, w, eight):
    v = [np.where(ww, x, np.nan) for x, ww in zip(shifts(a, eight), shifts(w, eight))]
    return np.nanmin(np.stack(v), 0), np.nanmax(np.stack(v), 0)
cls = [(0, 50), (50, 200), (200, 1e5)]
def report(name, out, depth):
    row = f"{name}: outside {np.mean(out > 1e-9):.2%}"
    for lo, hi in cls:
        c = (depth > lo) & (depth <= hi); o = out[c]
        row += f" | {lo:g}-{hi:g} m: {np.mean(o > 1e-9):.2%}, when outside median {np.median(o[o > 1e-9]) if (o > 1e-9).any() else 0:.3g}, 99% {np.quantile(o[o > 1e-9], .99) if (o > 1e-9).any() else 0:.3g}, max {o.max():.3g}"
    print(row, flush=True)
for run, mon in (("output000", "1970_01"), ("output002", "1970_07")):
    S = netCDF4.Dataset(R + f"{run}/ocean/ocean_step_snap__{mon}.nc"); F = netCDF4.Dataset(R + f"{run}/ocean/ocean_step_flux__{mon}.nc")
    acc = {}
    for n in range(160, 192):
        e0, e1 = f(S, "eta_t", n), f(S, "eta_t", n + 1)
        s0 = np.hypot(f(S, "usurf", n), f(S, "vsurf", n)); s1 = np.hypot(f(S, "usurf", n + 1), f(S, "vsurf", n + 1))
        tau = np.hypot(f(F, "tau_x", n), f(F, "tau_y", n)); wind = DT * tau / (RHO0 * DZ1)
        for eight in (False, True):
            k = "8" if eight else "4"
            lo, hi = rng(e0, wet, eight); acc.setdefault(f"eta {k} nbrs", []).append((np.maximum(lo - e1, e1 - hi).clip(0)[wet], ht[wet]))
            _, fast = rng(s0, wetu, eight)
            acc.setdefault(f"speed S0 {k} nbrs", []).append(((s1 - fast).clip(0)[wetu], hu[wetu]))
            acc.setdefault(f"speed S1 {k} nbrs (+wind)", []).append(((s1 - fast - wind).clip(0)[wetu], hu[wetu]))
    for name, v in acc.items():
        report(f"{mon} {name}", np.concatenate([a for a, _ in v]), np.concatenate([b for _, b in v]))
