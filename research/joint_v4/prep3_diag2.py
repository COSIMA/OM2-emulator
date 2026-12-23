"""joint3_1970's replayed heat and freshwater: where, and how much is runoff (MOM's runoff, calving fields)."""
import sys
import numpy as np, torch, netCDF4 as nc
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat, native_pool as npl
R = "/scratch/pawsey0364/txs156/OM2-emulator"
j = torch.load(f"{R}/ice/joint3_1970.pt", weights_only=False, mmap=True)
oc = torch.load(f"{R}/native/year_1970.pt", weights_only=False, mmap=True)
grid = nat.Grid(npl.MONTHLY_PATH, npl.WEATHER_PATH, npl.RESTORE_TARGET_PATH)
lat = np.broadcast_to(grid.latitude[:, None], grid.mask.shape).ravel()[grid.ocean_cells]
a_ = torch.as_tensor(grid.area).double()
aice = oc["aice"].double()
S = j["rest_noice"].shape[0]
sl = slice(1, S)
for c, name in ((0, "heat"), (1, "freshwater")):
    rest, app = j["rest_noice"][sl, c].double(), oc["coupled"][sl, c].double()
    fr = lambda sel: ((rest[:, sel] ** 2 * a_[sel]).sum() / (app[:, sel] ** 2 * a_[sel]).sum()).sqrt().item()
    allc = torch.ones(len(lat), dtype=torch.bool)
    icy = aice.max(0).values > 0.01
    print(f"{name}: all {fr(allc):.2%}, never-icy {fr(~icy):.2%}, icy {fr(icy):.2%}, tropics {fr(torch.from_numpy(np.abs(lat) < 20)):.2%}")
    print(f"  global-mean replayed {(rest * a_).sum(1).mean() / a_.sum():.4g}, applied {(app * a_).sum(1).mean() / a_.sum():.4g}")
    r2 = (rest ** 2).mean(0)
    top = torch.argsort(r2, descending=True)
    share = r2[top[:500]].mul(a_[top[:500]]).sum() / r2.mul(a_).sum()
    print(f"  the 500 worst cells (of {len(lat)}) hold {share:.0%} of the replayed variance")
    for cc in top[:5].tolist():
        jj, ii = divmod(int(grid.ocean_cells[cc]), grid.mask.shape[1])
        print(f"   j {jj} i {ii} lat {lat[cc]:.1f}: rms rest {r2[cc].sqrt():.3g}, mean rest {rest[:, cc].mean():.3g}, rms applied {app[:, cc].pow(2).mean().sqrt():.3g}, max aice {aice[:, cc].max():.2f}")
print("year_1970 keys:", list(oc.keys()))
