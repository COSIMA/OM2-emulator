import netCDF4 as nc, glob
for f in ["ocean_month.nc","ocean_grid.nc"]:
    d=nc.Dataset("/scratch/pawsey0364/txs156/OM2-emulator/rerun_step/output000/ocean/"+f)
    print(f, {k:(v.dimensions,v.shape) for k,v in d.variables.items() if len(v.shape)>=2})
print(sorted(glob.glob("/scratch/pawsey0364/txs156/OM2-emulator/rerun_step/output0*/ocean/ocean_month.nc"))[-1])
