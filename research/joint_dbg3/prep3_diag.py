"""Where is joint3_1970's replayed stress? by step parity, month, latitude band."""
import sys
import numpy as np, torch
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat, native_pool as npl
R = "/scratch/pawsey0364/txs156/OM2-emulator"
j = torch.load(f"{R}/ice/joint3_1970.pt", weights_only=False, mmap=True)
oc = torch.load(f"{R}/native/year_1970.pt", weights_only=False, mmap=True)
grid = nat.Grid(npl.MONTHLY_PATH, npl.WEATHER_PATH, npl.RESTORE_TARGET_PATH)
lat = np.broadcast_to(grid.latitude[:, None], grid.mask.shape).ravel()[grid.ocean_cells]
a_ = torch.as_tensor(grid.area).double()
rest, app = j["rest_noice"][:, 2:4].double(), oc["coupled"][:, 2:4].double()
aice = oc["aice"].double()
def frac(sel_s, sel_c=slice(None)):
    r, f = rest[sel_s][..., sel_c], app[sel_s][..., sel_c]
    w = a_[sel_c]
    return ((r ** 2 * w).sum() / (f ** 2 * w).sum()).sqrt().item()
S = rest.shape[0]; s = torch.arange(S)
print(f"all {frac(slice(None)):.2%}; even steps {frac(s % 2 == 0):.2%}; odd {frac(s % 2 == 1):.2%}; first step {frac(slice(0, 1)):.2%}")
ms = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]) * 16
print("by month:", " ".join(f"{frac(slice(ms[m], ms[m + 1])):.1%}" for m in range(12)))
for name, sel in (("tropics", np.abs(lat) < 20), ("N of 65", lat > 65), ("S of -55", lat < -55), ("20-55", (np.abs(lat) > 20) & (np.abs(lat) < 55))):
    print(f"{name}: {frac(slice(None), torch.from_numpy(sel)):.2%}")
icy = (aice.max(0).values > 0.01)
print(f"cells ever icy: {frac(slice(None), icy):.2%}; never icy: {frac(slice(None), ~icy):.2%}")
# the worst cells
r2 = (rest ** 2).mean((0, 1)); f2 = (app ** 2).mean((0, 1))
w = torch.argsort(r2, descending=True)[:8]
for c in w.tolist():
    jj, ii = divmod(int(grid.ocean_cells[c]), grid.mask.shape[1])
    print(f"cell j {jj} i {ii} lat {lat[c]:.1f}: rms rest {r2[c].sqrt():.3g}, applied {f2[c].sqrt():.3g}, max aice {aice[:, c].max():.2f}")
