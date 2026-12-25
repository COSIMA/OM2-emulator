import netCDF4 as nc, numpy as np
g = nc.Dataset("/scratch/pawsey0364/txs156/OM2-emulator/rerun_step/output000/ocean/ocean_grid.nc"); kmu = np.ma.filled(g["kmu"][:], 0)
for k in ("dxu", "dyu", "dxt", "dyt", "area_u", "area_t", "geolat_c", "geolon_c", "geolat_t", "geolon_t"):
    a = g[k][:]; m = np.ma.getmaskarray(a).squeeze(); print(k, "masked", int(m.sum()), "masked on ocean-u", int((m & (kmu > 0)).sum()), "zeros", int((np.ma.filled(a, 0) == 0).sum()))
print(g["xu_ocean"][:5], g["yu_ocean"][-3:])
