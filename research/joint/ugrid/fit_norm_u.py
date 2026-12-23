"""native.fit_normalisation's fit, for the corner (U-point) u, v only (2026-12-16): the same basis, years (1970-1980),
std floor (SURFACE_STD_FLOOR x the annual rms) and tendency_std recipe (fit_tendency_std), on native/ugrid/vel_YYYY.pt.
-> native/ugrid/normalisation_u.pt: state_mean, state_var (N_BASIS, 2, N), state_std_floor (2, N), tendency_std (2,)"""
import sys, time
import numpy as np, torch
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
torch.set_num_threads(16)
R = nat.NATIVE_CACHE / "ugrid"
base = torch.load(nat.NATIVE_CACHE / "normalisation.pt", weights_only=False)
years = base["years"]
t0 = time.time()
L = lambda y: torch.load(R / f"vel_{y}.pt", weights_only=False, mmap=True)
def passes(which, mean=None):
    gram, rhs = 0, 0
    for y in years:
        d = L(y); S = d["state"].shape[0]
        for k0 in range(0, S, 1024):
            steps = torch.arange(k0, min(S, k0 + 1024)) + d["first_step"]
            b = nat.basis(steps).double()                                   # (s, NB)
            x = d["state"][k0:k0 + len(steps)].double()                     # (s, 2, N)
            if which == "var":
                x = (x - torch.einsum("sb,bcn->scn", b, mean)) ** 2
            else:
                gram = gram + b.T @ b
            rhs = rhs + torch.einsum("sb,scn->bcn", b, x)
        print(f"{which} {y} {time.time() - t0:.0f} s", flush=True)
    return gram, rhs
gram, rhs = passes("mean")
inv = torch.linalg.inv(gram)
mean = torch.einsum("ab,bcn->acn", inv, rhs)
_, rhs_v = passes("var", mean)
var = torch.einsum("ab,bcn->acn", inv, rhs_v)
floor = var[0].clamp(min=0).sqrt() * nat.SURFACE_STD_FLOOR
umask = L(years[0])["umask"]
# dry corners (always 0): the tracer-cell statistics, so their z stays finite and constant
mean[:, :, ~umask] = 0.0
var[:, :, ~umask] = base["state_var"][:, 4:6, ~umask].double()
floor[:, ~umask] = base["state_std_floor"][4:6, ~umask].double()
# tendency_std as fit_tendency_std: area-weighted rms step change of z, 8 stretches of 128 steps a year
import netCDF4
g = netCDF4.Dataset("/scratch/pawsey0364/txs156/OM2-emulator/rerun/1970/ocean/ocean_grid.nc"); g.set_auto_mask(False)
oc = np.flatnonzero(np.load("/scratch/pawsey0364/txs156/OM2-emulator/research/joint/vbound/tmask.npy").ravel())
wt = torch.from_numpy(np.asarray(g["area_t"][:], np.float64).ravel()[oc]); wt = wt / wt.sum()
tot, cnt = torch.zeros(2, dtype=torch.float64), 0
for y in years:
    d = L(y); S = d["state"].shape[0]
    for k0 in torch.linspace(0, S - 129, 8).long().tolist():
        steps = torch.arange(k0, k0 + 129) + d["first_step"]
        b = nat.basis(steps).double()
        m = torch.einsum("sb,bcn->scn", b, mean); s = torch.maximum(torch.einsum("sb,bcn->scn", b, var).clamp(min=0).sqrt(), floor)
        z = (d["state"][k0:k0 + 129].double() - m) / s
        tot += ((z[1:] - z[:-1]) ** 2 * wt).sum(-1).sum(0); cnt += 128
tend = (tot / cnt).sqrt()
torch.save({"state_mean": mean.float(), "state_var": var.float(), "state_std_floor": floor.float(), "tendency_std": tend.float(),
            "years": years}, R / "normalisation_u.pt")
print(f"done: tendency_std u, v {tend.tolist()} (tracer cells {base['tendency_std'][4:6].tolist()}); annual std median "
      f"{var[0, :, umask].clamp(min=0).sqrt().median(-1).values.tolist()} vs tracer {base['state_var'][0, 4:6, umask].clamp(min=0).sqrt().median(-1).values.tolist()}; {time.time() - t0:.0f} s")
