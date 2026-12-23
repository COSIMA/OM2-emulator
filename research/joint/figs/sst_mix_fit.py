"""the rate at which ACCESS-OM2 mixes a shallow column's SST towards the column's mean temperature (2026-12-18): per cell
of depth <= 50 m, the gap g = SST - T_column, daily, 1970-2003; g's lag-1 day autocorrelation a gives k = -ln a per day
(a lower bound on the mixing rate: the day's heating keeps the gap going). Per depth class the median k; saved per cell
(0 deeper than 50 m) to research/joint_v10/vbound/sst_mix.npy (1/day)"""
import os, sys, numpy as np, torch, netCDF4
R = "/scratch/pawsey0364/txs156/OM2-emulator/"; sys.path.insert(0, R + "research/joint_v10"); os.chdir(R + "research/joint_v10"); os.environ["MODE"] = "eval"
import full; nat = full.nat; tm = np.flatnonzero(np.load("vbound/tmask.npy").ravel())
with netCDF4.Dataset(R + "rerun_step/output000/ocean/ocean_grid.nc") as g: ht = torch.from_numpy(np.asarray(g["ht"][:].filled(0), dtype=np.float64).ravel()[tm])
sh = ht <= 50; num = torch.zeros(int(sh.sum()), dtype=torch.float64); den = torch.zeros_like(num)
for y in range(1970, 2004):
    D = torch.load(R + f"native/ugrid/trainu_{y}.pt", map_location="cpu", weights_only=False, mmap=True)["daily"]
    g = (D[:, 2].double()[:, sh] - D[:, 0].double()[:, sh] / (nat.CP0 * nat.RHO0 * ht[sh]))
    num += (g[1:] * g[:-1]).sum(0); den += (g[:-1] ** 2).sum(0)
a = (num / den).clamp(1e-3, 0.999); k = -torch.log(a)
edges = [0, 13, 20, 30, 50]; out = torch.zeros_like(ht); hs = ht[sh]
for lo, hi in zip(edges[:-1], edges[1:]):
    c = (hs > lo) & (hs <= hi); m = float(k[c].median())
    print(f"depth ({lo},{hi}] m, {int(c.sum())} cells: lag-1 autocorrelation median {float(a[c].median()):.3f}, k median {m:.3f}/day "
          f"(e-folding {1 / m:.1f} days), k 10-90% {float(k[c].quantile(.1)):.3f}-{float(k[c].quantile(.9)):.3f}", flush=True)
    idx = torch.nonzero(sh).flatten()[c]; out[idx] = m
np.save("vbound/sst_mix.npy", out.numpy()); print("saved vbound/sst_mix.npy,", int((out > 0).sum()), "cells", flush=True)
