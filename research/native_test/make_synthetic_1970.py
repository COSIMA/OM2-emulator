"""A synthetic rerun year 1970 in the expected format (RERUN_NAMES, 1.5-h, snapshots stamped at the step's end, step
values at its centre, three files), from cycle 6's daily cache (daily_fields_v5 / daily_coupler_v4): each day's values
held over its 16 steps. Plumbing only: the columns are monthly means interpolated to days, so the budget does not close."""
import sys, time
import numpy as np, torch, netCDF4
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
C = "/scratch/pawsey0364/txs156/OM2-emulator/cache/"
OUT = "/scratch/pawsey0364/txs156/OM2-emulator/research/native_test/rerun/1970/"
f = torch.load(C + "daily_fields_v5.pt", weights_only=False, mmap=True)
c = torch.load(C + "daily_coupler_v4.pt", weights_only=False, mmap=True)
idx = f["ocean_index"].numpy(); H, W = f["mask"].shape; doy = f["day_of_year"]
days = 365; S = 16 * days
import os; os.makedirs(OUT, exist_ok=True)
def grid(x):
    g = np.full(H * W, np.nan, np.float32); g[idx] = x; return g.reshape(H, W)
import os; os.makedirs(OUT + "ocean", exist_ok=True); os.makedirs(OUT + "ice/OUTPUT", exist_ok=True)
files = {"snap": netCDF4.Dataset(OUT + "ocean/ocean_step_snap__1970_01.nc", "w"), "step": netCDF4.Dataset(OUT + "ocean/ocean_step_flux__1970_01.nc", "w")}
for kind, ds in files.items():
    ds.createDimension("time", None); ds.createDimension("yt_ocean", H); ds.createDimension("xt_ocean", W)
    t = ds.createVariable("time", "f8", ("time",)); t.units = "days since 0001-01-01 00:00:00"; t.calendar = "GREGORIAN"
base = (np.datetime64("1970-01-01") - np.datetime64("0001-01-01")).astype(int)       # proleptic days
var = {}
for key, (name, stamp, _) in nat.RERUN_NAMES.items():
    ds = files["snap" if stamp == nat.SNAPSHOT else "step"]
    var[key] = ds.createVariable(name, "f8" if key.endswith("int_rhodz") else "f4", ("time", "yt_ocean", "xt_ocean"), fill_value=-1e20)
t0 = time.time()
def day_values(d):
    z = f["state_z"][d].numpy(); m = f["state_mean"][doy[d]].numpy(); s_ = f["state_std"][doy[d]].numpy()
    x = z * s_ + m
    return {"temp_int_rhodz": x[0] / nat.CP0, "salt_int_rhodz": (4.0e6 - x[1]) * nat.S_REF, "sst": x[2], "sss": x[3], "usurf": x[4], "vsurf": x[5],
            "sfc_hflux_coupler": f["fluxes"][d, 0].numpy(), "sfc_hflux_pme": 0 * x[0], "sfc_hflux_from_runoff": 0 * x[0], "frazil_3d_int_z": 0 * x[0],
            "pme_river": f["fluxes"][d, 1].numpy(), "sfc_salt_flux_coupler": 0 * x[0], "sfc_salt_flux_restore": 0 * x[0],
            "tau_x": f["ice_tau_x"][d].numpy(), "tau_y": f["ice_tau_y"][d].numpy(), "aice": f["aice"][d].numpy()}
n_snap = 0
for d in range(days):
    v = day_values(d)
    for key, (name, stamp, _) in nat.RERUN_NAMES.items():
        g = np.repeat(grid(v[key])[None], 16, 0)
        if stamp == nat.SNAPSHOT:
            # the state at the end of step k is stamped at k + 2: records for k = -1 .. S-1
            if d == 0:
                var[key][0] = g[0]
            var[key][1 + 16 * d:1 + 16 * d + 16] = g
        else:
            var[key][16 * d:16 * d + 16] = g
    files["step"]["time"][16 * d:16 * d + 16] = base + d + (np.arange(16) + nat.STEP_VALUE) / 16
    if d == 0:
        files["snap"]["time"][0] = base + 1.0 / 16
    files["snap"]["time"][1 + 16 * d:1 + 16 * d + 16] = base + d + (np.arange(16) + 2.0) / 16
    if d % 60 == 0:
        print(d, f"{time.time() - t0:.0f} s", flush=True)
for ds in files.values():
    ds.close()
lines = ["year 1970"]
import hashlib, subprocess
out = subprocess.run("md5sum ocean/*.nc", shell=True, cwd=OUT, capture_output=True, text=True).stdout
open(OUT + "COMPLETE", "w").write("year 1970\n" + out)
open(OUT + ".pulled", "w").close()
print("done", time.time() - t0)
