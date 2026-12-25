import netCDF4 as nc
d = nc.Dataset("/scratch/pawsey0364/txs156/OM2-emulator/rerun_step/output040/ocean/ocean_daily.nc")
print([k for k in d.variables if "tau" in k or "hblt" in k or "ice" in k or "eta" in k])
print(nc.num2date(d["time"][:2], d["time"].units, d["time"].calendar))
