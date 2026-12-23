"""Where the bounded free run (joint_bias_vb, test) gains heat: the column heat change from its first to its later
Januaries, by latitude band (area-integrated, as W/m2 of the globe), against ACCESS-OM2's over the same years; and
the ice area/volume change by band."""
import sys, numpy as np, torch, netCDF4
R = "/scratch/pawsey0364/txs156/OM2-emulator"
f = torch.load(f"{R}/native/joint_bias_vb/free_test.pt", weights_only=False)
months = [m for m, _ in f["monthly"]]
maps = {m: x for m, x in f["monthly"]}
with netCDF4.Dataset(f"{R}/rerun/1970/ocean/ocean_grid.nc") as d:
    d.set_auto_mask(False)
    ht, area, lat = (np.asarray(d[k][:]) for k in ("ht", "area_t", "geolat_t"))
ocean = np.isfinite(ht) & (ht > 0) & (ht < 1e19)
area, lat = area[ocean], lat[ocean]
print("months", months[0], "->", months[-1], "channels", maps[months[0]].shape)
bands = [("Arctic >66N", lat > 66), ("N 45-66", (lat > 45) & (lat <= 66)), ("N 15-45", (lat > 15) & (lat <= 45)),
         ("tropics", np.abs(lat) <= 15), ("S 15-45", (lat < -15) & (lat >= -45)), ("S 45-60", (lat < -45) & (lat >= -60)),
         ("Antarctic <60S", lat < -60)]
A = area.sum()
for y0, y1 in (("2006-01", "2008-01"), ("2008-01", "2010-01"), ("2010-01", "2012-01")):
    if y1 not in maps:
        continue
    secs = (np.datetime64(y1) - np.datetime64(y0)).astype("timedelta64[s]").astype(float)
    e0, e1 = maps[y0].numpy().astype(np.float64), maps[y1].numpy().astype(np.float64)
    dh = e1[0] - e0[0]                                   # emulator column heat change, J/m2
    dt = e1[12] - e0[12]                                 # ACCESS-OM2 heat (channels: 6 ocean, 3 ice, 3 CICE, 6 ACCESS)
    print(f"\n{y0} -> {y1}: heat gain as W/m2 of the globe (emulator | ACCESS-OM2); ice area, volume change (emulator)")
    tot_e = (dh * area).sum() / A / secs; tot_t = (dt * area).sum() / A / secs
    print(f"  global: {tot_e:+.2f} | {tot_t:+.2f}")
    for name, m in bands:
        de = (dh[m] * area[m]).sum() / A / secs; dtr = (dt[m] * area[m]).sum() / A / secs
        da = ((e1[6] - e0[6])[m] * area[m]).sum() / 1e12; dv = ((e1[7] - e0[7])[m] * area[m]).sum() / 1e12
        print(f"  {name:15s} {de:+7.2f} | {dtr:+6.2f}   ice area {da:+6.2f} M km2, volume {dv:+6.1f} 10^3 km3")
