"""Is the emulator's Arctic line on the tripole fold? Error of ice volume / area by grid row j and along the line."""
import numpy as np, torch, netCDF4 as nc
R = "/scratch/pawsey0364/txs156/OM2-emulator"
f = torch.load(f"{R}/native/joint_pilot_maps/free_test.pt", weights_only=False)
M = torch.stack([x.float() for _, x in f["monthly"]]).numpy()
cells = torch.load(f"{R}/ice/ice_year_1970.pt", weights_only=False, mmap=True)["cells"].numpy()
H, W = 300, 360
def to2d(x):
    g = np.full(H * W, np.nan); g[cells] = x; return g.reshape(H, W)
with nc.Dataset(f"{R}/rerun_step/output000/ice/OUTPUT/iceh_inst.1970-01.nc") as d:
    tlat, tlon = np.asarray(d["TLAT"][:]), np.asarray(d["TLON"][:])
emu = to2d(M[:3, 7].mean(0)); cice = to2d(M[:3, 10].mean(0))   # JFM volume
err = emu - cice
print("rms vol error by row j (JFM), rows 280-299:")
for j in range(280, 300):
    print(j, f"{np.sqrt(np.nanmean(err[j] ** 2)):.3f}  lat {np.nanmean(tlat[j]):.1f}")
# grid-scale roughness: |second difference along i| by row, emulator vs CICE
for j in (200, 250, 270, 290, 299):
    r = lambda x: np.nanmean(np.abs(x[j, 2:] - 2 * x[j, 1:-1] + x[j, :-2]))
    print(f"row {j}: roughness emu {r(emu):.3f} cice {r(cice):.3f}")
# where are the 30 cells with the largest |error| jump to their row neighbour?
jump = np.abs(np.diff(err, axis=0))
idx = np.argsort(np.nan_to_num(jump).ravel())[-15:]
for k in idx:
    j, i = divmod(k, W)
    print(f"jump between rows {j},{j+1} at i {i}: {jump[j, i]:.2f}  (lat {tlat[j, i]:.1f}, lon {tlon[j, i]:.1f})")
