"""the shallow-column SST mixing, refitted (2026-12-19): v10's rates (sst_mix_fit.py) came from the lag-1 autocorrelation of
the gap g = SST - T_column itself, which a cell's lasting stratification (its usual gap) keeps near 1: 25-170 days. Here
the usual gap is taken out first, per cell and calendar month (1970-2003), and the rate is that of the departure g' =
g - G(month): how fast ACCESS-OM2 mixes an unusual gap away. The SST then relaxes to T_column + G(month), not to
T_column, so a cell's normal stratification stays. -> research/joint_v10/vbound/sst_mix2.pt: "rate" (N,) 1/day (0 deeper
than 50 m), "gap" (12, N) C, and per depth class the medians"""
import os, sys, datetime, numpy as np, torch, netCDF4
R = "/scratch/pawsey0364/txs156/OM2-emulator/"; sys.path.insert(0, R + "research/joint_v10"); os.chdir(R + "research/joint_v10"); os.environ["MODE"] = "eval"
import full; nat = full.nat; tm = np.flatnonzero(np.load("vbound/tmask.npy").ravel())
with netCDF4.Dataset(R + "rerun_step/output000/ocean/ocean_grid.nc") as g: ht = torch.from_numpy(np.asarray(g["ht"][:].filled(0), dtype=np.float64).ravel()[tm])
sh = ht <= 50; hs = ht[sh]; years = range(1970, 2004)
def gaps(y):
    D = torch.load(R + f"native/ugrid/trainu_{y}.pt", map_location="cpu", weights_only=False, mmap=True)["daily"]
    g = D[:, 2].double()[:, sh] - D[:, 0].double()[:, sh] / (nat.CP0 * nat.RHO0 * hs)
    mon = torch.tensor([(datetime.date(y, 1, 1) + datetime.timedelta(days=k)).month - 1 for k in range(g.shape[0])])
    return g, mon
S = torch.zeros(12, int(sh.sum()), dtype=torch.float64); C = torch.zeros(12, 1, dtype=torch.float64)
for y in years:
    g, mon = gaps(y); S.index_add_(0, mon, g); C.index_add_(0, mon, torch.ones(len(mon), 1, dtype=torch.float64))
G = S / C
num = torch.zeros(int(sh.sum()), dtype=torch.float64); den = torch.zeros_like(num)
for y in years:
    g, mon = gaps(y); a = g - G[mon]; num += (a[1:] * a[:-1]).sum(0); den += (a[:-1] ** 2).sum(0)
r1 = (num / den).clamp(1e-3, 0.999); k = -torch.log(r1)
edges = [0, 13, 20, 30, 50]; rate = torch.zeros_like(ht); gap = torch.zeros(12, len(ht), dtype=torch.float64)
gap[:, sh] = G; idx = torch.nonzero(sh).flatten()
for lo, hi in zip(edges[:-1], edges[1:]):
    c = (hs > lo) & (hs <= hi); m = float(k[c].median())
    print(f"depth ({lo},{hi}] m, {int(c.sum())} cells: lag-1 autocorrelation of the departure median {float(r1[c].median()):.3f}, k median {m:.3f}/day "
          f"(e-folding {1 / m:.1f} days), 10-90% {float(k[c].quantile(.1)):.3f}-{float(k[c].quantile(.9)):.3f}; usual gap |G| median {float(G[:, c].abs().median()):.2f} C, 95% {float(G[:, c].abs().flatten().quantile(.95)):.2f}", flush=True)
    rate[idx[c]] = m
torch.save({"rate": rate.float(), "gap": gap.float()}, "vbound/sst_mix2.pt"); print("saved vbound/sst_mix2.pt", flush=True)
