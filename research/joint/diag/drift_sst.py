"""The bounded free run's SST, SSS and column-mean temperature against ACCESS-OM2's, by latitude band, in Januaries"""
import numpy as np, torch, netCDF4
R = "/scratch/pawsey0364/txs156/OM2-emulator"
f = dict(torch.load(f"{R}/native/joint_bias_vb/free_test.pt", weights_only=False)["monthly"])
with netCDF4.Dataset(f"{R}/rerun/1970/ocean/ocean_grid.nc") as d:
    d.set_auto_mask(False)
    ht, area, lat = (np.asarray(d[k][:]) for k in ("ht", "area_t", "geolat_t"))
ocean = np.isfinite(ht) & (ht > 0) & (ht < 1e19)
area, lat, depth = area[ocean], lat[ocean], ht[ocean]
bands = [("Arctic >66N", lat > 66), ("N 15-66", (lat > 15) & (lat <= 66)), ("tropics", np.abs(lat) <= 15),
         ("S 15-60", (lat < -15) & (lat >= -60)), ("Antarctic", lat < -60)]
w = lambda x, m: (x[m] * area[m]).sum() / area[m].sum()
for y in ("2006-01", "2008-01", "2010-01", "2012-01"):
    e = f[y].numpy().astype(np.float64)
    print(y, " | ".join(f"{n}: SST {w(e[2], m):.2f} ({w(e[14], m):.2f}) colT {w(e[0] / (1035 * 3992 * depth), m):.3f} "
                         f"({w(e[12] / (1035 * 3992 * depth), m):.3f})" for n, m in bands))
