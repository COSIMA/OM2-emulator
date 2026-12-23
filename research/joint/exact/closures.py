"""Which ice-ocean couplings can the emulator compute exactly? Tests on CICE's per-step output (rerun_step, Jan 1970,
days 30-40) and MOM's corner velocities (native/ugrid/vel_1970.pt). 2026-12-16.
  T1 CICE's uocn, vocn at record k  ==  MOM's corner usurf, vsurf at the end of step k-1 ?
  T2 CICE's strocn  ==  the quadratic drag  aiu rhow dragio |du| du,  du = uocn - uvel  (corners) ?
  T3 fresh_ai  ==  the thermodynamic mass change (congel, frazil, snoice, meltt, meltb, meltl, melts) ?  (least squares)
  T4 fsalt_ai  ==  ice_ref_salinity x the ice mass change ?  (least squares)
"""
import glob, sys
import numpy as np, netCDF4, torch

K0, K1 = 30 * 16, 40 * 16
f = sorted(glob.glob("/scratch/pawsey0364/txs156/OM2-emulator/rerun_step/output000/ice/OUTPUT/iceh_inst.*.nc"))
f = [p for p in f if ".tmp" not in p][0]
d = netCDF4.Dataset(f); d.set_auto_mask(False)
def g(k, cat=None):
    v = d[k]; x = np.asarray(v[K0:K1] if cat is None else v[K0:K1, cat]).astype(np.float64)
    x[np.abs(x) > 1e19] = np.nan
    return x
tm = np.asarray(d["tmask"][:]) > 0.5
uarea, tarea = np.asarray(d["uarea"][:], float), np.asarray(d["tarea"][:], float)
aice = np.nan_to_num(g("aice_1"))
uvel, vvel, uocn, vocn = (g(k) for k in ("uvel_1", "vvel_1", "uocn_1", "vocn_1"))
sx, sy = g("strocnx_1"), g("strocny_1")
H, W = tm.shape
r = lambda s: f"{s:.3g}"

# T1
vel = torch.load("/scratch/pawsey0364/txs156/OM2-emulator/native/ugrid/vel_1970.pt", weights_only=False, mmap=True)
oc = np.flatnonzero(np.load("/scratch/pawsey0364/txs156/OM2-emulator/research/joint/vbound/tmask.npy").ravel())
um = vel["umask"].numpy()
for lag in (-2, -1, 0):
    mom = vel["state"][K0 + lag:K1 + lag].numpy()                                   # (n, 2, N)
    cu = uocn.reshape(len(uocn), -1)[:, oc]
    ok = um[None] & np.isfinite(cu)
    e = np.abs(cu - mom[:, 0])[ok]
    print(f"T1 lag {lag}: |CICE uocn - MOM corner u| max {r(e.max())} rms {r(np.sqrt((e**2).mean()))}  (|u| rms {r(np.sqrt((cu[ok]**2).mean()))})")

# T2: aiu = CICE to_ugrid(aice): tarea-weighted mean of the 4 cells, / uarea, x umask
def to_u(a):
    a = np.nan_to_num(a) * tarea
    e = np.roll(a, -1, -1); n = np.concatenate([a[..., 1:, :], a[..., -1:, :] * 0], -2); ne = np.roll(n, -1, -1)
    return 0.25 * (a + e + n + ne) / uarea
aiu = to_u(aice)
du, dv = uocn - uvel, vocn - vvel
sp = np.sqrt(du ** 2 + dv ** 2)
ok = np.isfinite(sx) & np.isfinite(du) & (aiu > 0.05)
for name, model in (("rhow dragio |du| du", 1026 * 0.00536 * sp * du), ("x aiu", 1026 * 0.00536 * sp * du * aiu),
                    ("rhow dragio |du| du (ustar_min)", 1026 * 0.00536 * np.maximum(sp, 0.0005 / np.sqrt(0.00536)) * du)):
    for sgn in (1, -1):
        e = (sx - sgn * model)[ok]
        print(f"T2 strocnx vs {'+' if sgn > 0 else '-'}{name}: rel rms err {r(np.sqrt((e**2).mean() / (sx[ok]**2).mean()))}")

# T3, T4: least squares on the thermodynamic rates (cm/day grid means)
names = ["congel_1", "frazil_1", "snoice_1", "meltt_1", "meltb_1", "meltl_1", "melts_1"]
X = np.stack([np.nan_to_num(g(k)) for k in names], -1).reshape(-1, len(names))
for target in ("fresh_ai_1", "fsalt_ai_1"):
    y = np.nan_to_num(g(target)).ravel()
    sel = (np.abs(X).sum(1) > 0) | (np.abs(y) > 0)
    coef, *_ = np.linalg.lstsq(X[sel], y[sel], rcond=None)
    res = y[sel] - X[sel] @ coef
    print(f"T3/4 {target}: coefs " + " ".join(f"{n[:-2]} {c:.4g}" for n, c in zip(names, coef)) +
          f"  rel rms residual {r(np.sqrt((res**2).mean() / (y[sel]**2).mean()))}")
