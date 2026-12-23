import netCDF4
R='/scratch/pawsey0364/txs156/OM2-emulator/rerun/1990/ocean/'
for n in ('ocean_step_flux__1990_01','ocean_step_snap__1990_01','ocean_month','ocean_daily','ocean_grid'):
    g=netCDF4.Dataset(R+n+'.nc'); print(n,[(k,v.shape[0]) for k,v in g.variables.items() if v.ndim>=2],flush=True)
