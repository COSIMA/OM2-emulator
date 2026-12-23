import netCDF4
g=netCDF4.Dataset('/scratch/pawsey0364/txs156/OM2-emulator/rerun_step/output000/ocean/ocean_grid.nc'); la=g['geolat_t'][:]; lo=g['geolon_t'][:]; ht=g['ht'][:]
for j,i in [(198,200),(295,161),(137,41),(225,149),(77,230),(296,163),(274,40)]:
    print((j,i), round(float(la[j,i]),1), round(float(lo[j,i])%360,1), 'depth', round(float(ht[j,i])))
