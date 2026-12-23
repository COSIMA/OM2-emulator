"""Is CICE's frzmlt (MOM's pfmice, capped at -200) a function of the ocean state at the end of the step before?
  melt side:  (Tf(SSS) - SST) rho0 cp h1 / dt, Tf = -0.054 SSS (ktherm 1), h1 = top cell thickness
  freeze side: MOM's frazil heat (frazil_3d_int_z) of the step"""
import sys
import numpy as np, netCDF4 as nc, torch
R = "/scratch/pawsey0364/txs156/OM2-emulator"
ice = torch.load(f"{R}/ice/ice_year_1970.pt", weights_only=False, mmap=True)
cells = ice["cells"].numpy()
K = np.arange(160, 400)
fo = ice["from_ocean"][K].double()
sst, sss, frz = fo[:, 0], fo[:, 1], fo[:, 4]
w = torch.load(f"{R}/cache/coupler_weather_all_v1.pt", weights_only=False, mmap=True)
h1 = torch.as_tensor(w["top_cell_mass"][0]).double() / 1035.0           # Jan 1970 top cell, m
with nc.Dataset(f"{R}/rerun_step/output000/ocean/ocean_step_flux__1970_01.nc") as ds:
    ds.set_auto_mask(False)
    fr = np.asarray(ds["frazil_3d_int_z"][K[0] - 1:K[-1] + 2], dtype=np.float64)
fr[np.abs(fr) > 1e19] = 0
fr = torch.from_numpy(fr.reshape(len(fr), -1)[:, cells])
melt = (-0.054 * sss - sst) * 1035.0 * 3992.10322329649 * h1 / 5400.0
a = ice["area"].double()
neg = frz < 0
def rep(name, x, y, sel):
    x, y = x[sel], y[sel]
    s = (x * y).sum() / (y * y).sum()
    print(f"{name}: n {sel.sum().item()}, corr {np.corrcoef(x, y)[0, 1]:.5f}, slope {s:.4f}, "
          f"rms resid/rms {((x - s * y).pow(2).mean().sqrt() / x.pow(2).mean().sqrt()).item():.3e}", flush=True)
rep("frzmlt<0 vs melt formula", frz, melt.clamp(min=-200), neg & (melt > -200))
rep("frzmlt<0 vs melt formula, uncapped", frz, melt, neg & (melt > -200))
print("frzmlt at -200 exactly:", (frz <= -199.999).double().mean().item(), "formula below -200:", (melt < -200).double().mean().item())
for lag in (-1, 0, 1, 2):
    rep(f"frzmlt>0 vs frazil_3d_int_z[k{lag:+d}]", frz, fr[1 + lag:1 + lag + len(K)], frz > 0)
