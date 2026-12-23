"""CICE's ice-ocean stress from its drag law (cice_in.nml: dragio 0.00536, cosw 1, sinw 0), on its own U-cell fields,
against the strocnx, strocny it saved (January 1970, steps 160-400)."""
import numpy as np, netCDF4 as nc
f = "/scratch/pawsey0364/txs156/OM2-emulator/rerun_step/output000/ice/OUTPUT/iceh_inst.1970-01.nc"
ds = nc.Dataset(f); ds.set_auto_mask(False)
names = sorted(ds.variables)
print([n for n in names if any(k in n.lower() for k in ("vel", "ocn", "str", "angle", "aice", "uarea", "tarea", "rho"))])
K = slice(160, 400)
g = lambda n: np.where(np.abs(ds[n][K]) > 1e19, np.nan, ds[n][K]).astype(np.float64)
u, v, uo, vo, sx, sy = (g(n) for n in ("uvel_1", "vvel_1", "uocn_1", "vocn_1", "strocnx_1", "strocny_1"))
aice = g("aice_1")
# aiu: CICE's t2u average of aice (the 4 t-cells around the u-corner NE of t(j, i), weighted by tarea)
ta = np.asarray(ds["tarea"][:], dtype=np.float64)
north = lambda x: np.concatenate([x[..., 1:, :], x[..., -1:, :]], -2)
east = lambda x: np.roll(x, -1, -1)
w = [ta, east(ta), north(ta), north(east(ta))]
a4 = [np.nan_to_num(aice), east(np.nan_to_num(aice)), north(np.nan_to_num(aice)), north(east(np.nan_to_num(aice)))]
aiu = sum(wi * ai for wi, ai in zip(w, a4)) / sum(w)
rhow = 1026.0
du, dv = uo - u, vo - v
spd = np.sqrt(du ** 2 + dv ** 2)
for label, factor in (("per ice area (no aiu)", 1.0), ("x aiu", aiu)):
    px, py = rhow * 0.00536 * spd * du * factor, rhow * 0.00536 * spd * dv * factor
    for name, p, t in (("x", px, sx), ("y", py, sy)):
        ok = np.isfinite(p) & np.isfinite(t) & (aice > 0.15)
        pp, tt = p[ok], t[ok]
        print(f"{label:22s} strocn{name}: rms CICE {np.sqrt((tt**2).mean()):.4g}, resid {np.sqrt(((tt-pp)**2).mean())/np.sqrt((tt**2).mean()):.2%}, "
              f"slope {(tt*pp).sum()/(pp*pp).sum():.4f}, corr {np.corrcoef(tt, pp)[0,1]:.5f}", flush=True)
