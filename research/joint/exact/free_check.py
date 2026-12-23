"""free_check.py RUN...: a free run's monthly means against CICE / ACCESS-OM2: ice volume in cells without ice (phantom),
the hemispheres' ice, heat drift, and the stripes: rms of the row-to-row (j) second difference of column heat, emulator minus ACCESS-OM2."""
import sys, numpy as np, torch
R = "/scratch/pawsey0364/txs156/OM2-emulator/"
tm = np.load(R + "research/joint/vbound/tmask.npy").astype(bool); c = np.flatnonzero(tm.ravel()); jj = np.unravel_index(c, tm.shape)[0]
ar = torch.load(R + "research/joint/vbound/cice_areas.pt", weights_only=False)["tarea"].double().flatten(); ar = (ar if len(ar) == len(c) else ar[torch.from_numpy(c)]).numpy()
def stripes(v, ax):
    g = np.full(tm.size, np.nan); g[c] = v / 1e9; g = g.reshape(tm.shape)
    d = g - .5 * (np.roll(g, 1, ax) + np.roll(g, -1, ax)); d = d[2:-2]
    return np.sqrt(np.nanmean(d ** 2))
south = jj < 150
for r in sys.argv[1:]:
    f = torch.load(f"{R}native/{r}/free_test.pt", weights_only=False, mmap=True); m = f["monthly"]; print("==", r, len(f["rows"]), "days")
    seen = {}
    for t, x in m: seen[t] = x
    ks = sorted(seen); pick = [k for k in ks if k[5:] in ("01", "07")] + ([ks[-1]] if ks[-1][5:] not in ("01", "07") else [])
    for t in pick:
        x = seen[t].double().numpy(); V, T = x[7] * ar / 1e12, x[10] * ar / 1e12; p = x[6] < 1e-3; d = (x[0] - x[12]) / 1e9
        print(f"{t} vol N {V[~south].sum():6.1f} ({T[~south].sum():5.1f}) S {V[south].sum():6.1f} ({T[south].sum():5.1f}) phantom {V[p].sum():7.3f} | area N {(x[6]*ar)[~south].sum()/1e12:5.1f} ({(x[9]*ar)[~south].sum()/1e12:5.1f}) S {(x[6]*ar)[south].sum()/1e12:5.1f} ({(x[9]*ar)[south].sum()/1e12:5.1f}) | heat err {(d*ar).sum()/ar.sum():+6.2f} rms {np.sqrt((d*d*ar).sum()/ar.sum()):5.2f} | stripes N-S {stripes(x[0]-x[12],0):5.2f} E-W {stripes(x[0]-x[12],1):5.2f}")
