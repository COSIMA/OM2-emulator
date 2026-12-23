"""Where joint_u3 (epoch 8)'s free run piles up ice: monthly means of free_test.pt (rows: 0-5 ocean, 6 area, 7 volume, 8 snow,
9-11 CICE's, 12-17 ACCESS-OM2's ocean)."""
import numpy as np, torch
R = "/scratch/pawsey0364/txs156/OM2-emulator/"
f = torch.load(R + "native/joint_u3_free_epoch_008/free_test.pt", weights_only=False, mmap=True)
ar = torch.load(R + "research/joint/vbound/cice_areas.pt", weights_only=False)
area = ar["tarea"].double().flatten(); m = dict(f["monthly"])
tm = np.load(R + "research/joint/vbound/tmask.npy"); cells = np.flatnonzero(tm.ravel()); N = m["2005-02"].shape[1]
if len(area) != N: area = area[torch.from_numpy(cells)]
jj, ii = np.unravel_index(cells, tm.shape); jj = torch.from_numpy(jj)
print("cells", N, len(cells), "grid", tm.shape)
for t in ("2005-02", "2005-04", "2005-07", "2005-10", "2006-01", "2006-07", "2007-01", "2008-01"):
    x = m[t].double(); V = x[7] * area / 1e12; T = x[10] * area / 1e12; tot = V.sum(); s = V.sort(descending=True)
    n50 = int((s.values.cumsum(0) < tot / 2).sum()) + 1
    print(f"{t}: volume {tot:.1f} (CICE {T.sum():.1f}); half of it in {n50} cells, 90% in {int((s.values.cumsum(0) < .9 * tot).sum()) + 1}; max mean thickness {float(x[7].max()):.0f} m (CICE {float(x[10].max()):.1f}); cells >20 m {int((x[7] > 20).sum())}; "
          f"snow {float((x[8]*area).sum()/1e12):.1f} (CICE {float((x[11]*area).sum()/1e12):.1f})")
a, b = m["2006-01"].double(), m["2007-01"].double(); d = (b[7] - a[7]) * area / 1e12
top = d.sort(descending=True).indices[:8]
print("growth 2006-01 -> 2007-01 total", float(d.sum()), "top 100 cells", float(d.sort(descending=True).values[:100].sum()), "top 1000", float(d.sort(descending=True).values[:1000].sum()))
big = b[7] > 20; H = tm.shape[0]
print("thick cells: n", int(big.sum()), "ice area mean", float(b[6][big].mean()), "CICE area there", float(b[9][big].mean()), "CICE thickness", float(b[10][big].mean()), "SST model", float(b[2][big].mean()), "ACCESS", float(b[14][big].mean()))
w = np.pad(tm.astype(bool), ((1, 1), (0, 0))); w = np.concatenate([w[:, -1:], w, w[:, :1]], 1)
coast = torch.from_numpy((~(w[:-2, 1:-1] & w[2:, 1:-1] & w[1:-1, :-2] & w[1:-1, 2:])).ravel()[cells])
print("coastal share of thick cells", float(coast[big].double().mean()), "of growth", float(d[coast].sum() / d.sum()), "coastal share of CICE-ice cells", float(coast[b[9] > .15].double().mean()))
for k in top.tolist(): print("  cell j,i", int(jj[k]), int(ii[k]), "thick", round(float(b[7][k]), 1), "area", round(float(b[6][k]), 2), "CICE", round(float(b[10][k]), 2), "sst", round(float(b[2][k]), 2), "sss", round(float(b[3][k]), 2), "coast", bool(coast[k]))
