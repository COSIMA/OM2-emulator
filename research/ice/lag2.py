import numpy as np, netCDF4 as nc
D = "/scratch/pawsey0364/txs156/OM2-emulator/rerun_step/output000"
ice = nc.Dataset(f"{D}/ice/OUTPUT/iceh_inst.1970-01.nc"); sn = nc.Dataset(f"{D}/ocean/ocean_step_snap__1970_01.nc")
K = slice(200, 400); tm = ice["tmask"][:] > 0.5
ci = np.ma.filled(ice["sst_1"][K].astype(np.float64), np.nan)
for lag in (-2, -1, 0, 1):
    o = np.ma.filled(sn["surface_temp"][K.start + lag:K.stop + lag].astype(np.float64), np.nan)
    o = o - 273.15 if np.nanmean(o) > 100 else o
    d = (ci - o)[:, tm]; ok = np.isfinite(d)
    print(f"CICE sst[k] - MOM surface_temp[k{lag:+d}]: rms {np.sqrt(np.mean(d[ok]**2)):.3e}, max {np.abs(d[ok]).max():.3e}", flush=True)
for v in ("frzmlt_1",):
    print(v, "nonzero frac", float((np.ma.filled(ice[v][K], 0) != 0)[:, tm].mean()), flush=True)
