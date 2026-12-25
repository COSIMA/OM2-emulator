"""v16 (2026-12-22): the surface-column mixing's table from ACCESS-OM2 1970-2003 (joint_colmix/decay.py): per cell the
usual gap G (SST - T_column, SSS - S_column) per calendar month, and the rate at which a departure from it decays, the
median of its depth class (as sst_mix_fit2.py), for every column -> vbound/colmix.pt: rate (2, N) 1/day, gap (2, 12, N)"""
import torch
D = torch.load("/scratch/pawsey0364/txs156/OM2-emulator/research/joint/figs/surface_column_decay.pt"); P, G, ht = D["P"].double(), D["G"].double(), D["ht"].double()
k = -torch.log((P[0] / P[1]).clamp(1e-4, 0.9999)); rate = torch.zeros(2, len(ht), dtype=torch.float64)
edges = [0, 13, 20, 30, 50, 200, 1000, 3000, 7000]
for lo, hi in zip(edges[:-1], edges[1:]):
    c = (ht > lo) & (ht <= hi)
    for v in range(2): rate[v, c] = k[v, c].median()
    print(f"({lo},{hi}] m: SST {float(rate[0, c][0]):.3f}/day, SSS {float(rate[1, c][0]):.3f}/day")
assert (rate > 0).all() and torch.isfinite(G).all()
torch.save({"rate": rate.float(), "gap": G.float()}, "vbound/colmix.pt"); print("saved", tuple(G.shape))
