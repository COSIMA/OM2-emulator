"""stress_test4.py's comparison, with the current CICE's gfdl_ocean_fluxes actually uses: ssuo/uocn at the same (j, i),
unaveraged (cpl_forcing_handler.F90 lines 367, 1056)."""
exec(open("stress_test4.py").read().split("base = bulk(")[0])
report("u_to_t currents (now)", *bulk(*winds["float32 remap"], *currents["u_to_t"]))
report("CICE: uocn at same index", *bulk(*winds["float32 remap"], uo_u, vo_u))
