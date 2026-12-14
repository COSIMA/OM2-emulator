import netCDF4 as nc
w=nc.Dataset('/scratch/pawsey0364/txs156/OM2-emulator/data/jra_flux/rmp_jrar_to_cict_CONSERV.nc')
print({k:v.size for k,v in w.dimensions.items()}); print({a:getattr(w,a) for a in w.ncattrs()})
print(w['src_grid_dims'][:], w['dst_grid_dims'][:]); print(w['src_grid_center_lat'][:3], w['src_grid_center_lon'][:3])
