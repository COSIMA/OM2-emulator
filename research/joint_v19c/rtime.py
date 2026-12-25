import time, netCDF4 as nc, numpy as np
t = time.time(); R = "/scratch/pawsey0364/txs156/OM2-emulator/rerun_step/output040/ocean/"
d = nc.Dataset(R + "ocean_daily.nc"); print("open daily %.1fs" % (time.time() - t), flush=True)
u = d["usurf"][:]; print("usurf read %.1fs" % (time.time() - t), u.shape, flush=True)
s = nc.Dataset(R + "ocean_step_flux__1980_01.nc"); print("open flux %.1fs" % (time.time() - t), flush=True)
print("flux vars", [k for k in s.variables if "tau" in k], s["tau_x"].shape, s["tau_x"].chunking() if hasattr(s["tau_x"], "chunking") else "", flush=True)
x = s["tau_x"][:31]; print("tau_x 31 steps %.1fs" % (time.time() - t), flush=True)
