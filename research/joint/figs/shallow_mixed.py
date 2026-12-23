"""is a shallow column well mixed in ACCESS-OM2? per depth class: how far its mean temperature and salinity sit from its
SST and SSS (daily means, 1975, 1990, 2003), and how many cells each class holds"""
import os, sys, numpy as np, torch, netCDF4
R = "/scratch/pawsey0364/txs156/OM2-emulator/"; sys.path.insert(0, R + "research/joint_v10"); os.chdir(R + "research/joint_v10"); os.environ["MODE"] = "eval"
import full; nat = full.nat; tm = np.flatnonzero(np.load("vbound/tmask.npy").ravel())
with netCDF4.Dataset(R + "rerun_step/output000/ocean/ocean_grid.nc") as g: ht = torch.from_numpy(np.asarray(g["ht"][:].filled(0), dtype=np.float64).ravel()[tm])
edges = [0, 13, 20, 30, 50, 100, 200, 1e5]
for y in (1975, 1990, 2003):
    D = torch.load(R + f"native/ugrid/trainu_{y}.pt", map_location="cpu", weights_only=False, mmap=True)["daily"]
    m = nat.RHO0 * ht; Tc = D[:, 0].double() / (nat.CP0 * m); Sc = D[:, 1].double() / m; sst, sss = D[:, 2].double(), D[:, 3].double()
    dT, dS = (Tc - sst).abs(), (Sc - sss).abs()
    for a, b in zip(edges[:-1], edges[1:]):
        k = (ht > a) & (ht <= b)
        if k.any():
            t, s_ = dT[:, k], dS[:, k]
            print(f"{y} depth ({a:g},{b:g}] m, {int(k.sum())} cells: |T_column - SST| median {float(t.median()):.2f} C, 95% {float(t.quantile(.95)) if t.numel() < 1.6e7 else float(t.flatten()[::7].quantile(.95)):.2f}, share > 0.5 C {float((t > .5).double().mean()):.2f}; "
                  f"|S_column - SSS| median {float(s_.median()):.2f}, 95% {float(s_.flatten()[::7].quantile(.95)):.2f}", flush=True)
