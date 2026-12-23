"""2026-12-22: how fast does ACCESS-OM2 (1970-2003, daily) remove a departure of the surface from its column? For SST and
SSS, the gap g = surface - column mean, its usual value G(cell, month) taken out: a = g - G. Per cell the lag-1 regression
of a, all days and split by the sign of a (too warm/salty against too cold/fresh for its column), e-folding rate
k = -ln(r1) per day; medians by depth class. Extends joint/figs/sst_mix_fit2.py (SST, <= 50 m) to every depth and SSS"""
import os, sys, datetime, numpy as np, torch, netCDF4
from multiprocessing import Pool
R = "/scratch/pawsey0364/txs156/OM2-emulator/"; sys.path.insert(0, R + "research/joint_v10"); os.chdir(R + "research/joint_v10"); os.environ["MODE"] = "eval"
import full; nat = full.nat; tm = np.flatnonzero(np.load("vbound/tmask.npy").ravel()); torch.set_num_threads(1)
with netCDF4.Dataset(R + "rerun_step/output000/ocean/ocean_grid.nc") as g: ht = torch.from_numpy(np.asarray(g["ht"][:].filled(0), dtype=np.float64).ravel()[tm])
years = list(range(1970, 2004))
def gaps(y):
    D = torch.load(R + f"native/ugrid/trainu_{y}.pt", map_location="cpu", weights_only=False, mmap=True)["daily"]
    gT = D[:, 2].double() - D[:, 0].double() / (nat.CP0 * nat.RHO0 * ht)
    gS = D[:, 3].double() - D[:, 1].double() / (nat.RHO0 * ht)
    mon = torch.tensor([(datetime.date(y, 1, 1) + datetime.timedelta(days=k)).month - 1 for k in range(gT.shape[0])])
    return torch.stack([gT, gS]), mon
def sums(y):
    g, mon = gaps(y); S = torch.zeros(2, 12, len(ht), dtype=torch.float64); C = torch.zeros(12, dtype=torch.float64)
    for m in range(12): k = mon == m; S[:, m] = g[:, k].sum(1); C[m] = k.sum()
    return S, C
def prods(args):
    y, G = args; g, mon = gaps(y); a = g - G[:, mon]; a0, a1 = a[:, :-1], a[:, 1:]; o = []
    for sel in (torch.ones_like(a0, dtype=torch.bool), a0 > 0, a0 < 0):
        o += [(a1 * a0 * sel).sum(1), (a0 * a0 * sel).sum(1)]
    o.append((a0 ** 2).sum(1)); o.append(torch.tensor(a0.shape[1]).double().expand(len(ht)))
    return torch.stack([x if x.dim() == 2 else x[None].expand(2, -1) for x in o])
if __name__ == "__main__":
    with Pool(34) as p:
        r = p.map(sums, years); S = sum(x[0] for x in r); C = sum(x[1] for x in r); G = S / C[None, :, None]
        P = sum(p.map(prods, [(y, G) for y in years]))
    edges = [0, 13, 20, 30, 50, 200, 1000, 3000, 7000]
    for v, (name, unit) in enumerate((("SST", "C"), ("SSS", "psu"))):
        sd = (P[6, v] / P[7, v]).sqrt()
        for lo, hi in zip(edges[:-1], edges[1:]):
            c = (ht > lo) & (ht <= hi); out = []
            for j, lab in enumerate(("all", "above usual", "below usual")):
                r1 = (P[2 * j, v, c] / P[2 * j + 1, v, c]).clamp(1e-4, 0.9999); k = -torch.log(r1)
                out.append(f"{lab} k {float(k.median()):.3f}/day (10-90% {float(k.quantile(.1)):.3f}-{float(k.quantile(.9)):.3f})")
            print(f"DECAY {name} depth ({lo},{hi}] m, {int(c.sum())} cells: departure sd median {float(sd[c].median()):.3f} {unit}; usual gap |G| median {float(G[v][:, c].abs().median()):.2f}; " + "; ".join(out), flush=True)
    torch.save({"G": G.float(), "P": P.float(), "ht": ht.float()}, R + "research/joint/figs/surface_column_decay.pt"); print("SAVED", flush=True)
