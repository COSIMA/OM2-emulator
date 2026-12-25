import sys, numpy as np, torch
sys.path.insert(0, "."); import friction as fr
f = fr.HorizontalFriction("cpu"); um = f.um; m = torch.zeros(1, dtype=torch.long)
ii, jj = torch.meshgrid(torch.arange(300), torch.arange(360), indexing="ij"); x = ((-1.0) ** (ii + jj)).double()[None] * um * 0.1; y = 0 * x
u, v = x, y; ten, stn = f.strains(u, v); a_l = f.lap_a[m]
lap = f.divergence(ten, stn, [[a_l, a_l], [a_l, a_l]])[0]
a_b = [[torch.sqrt(torch.minimum(f.crit_b, f.back_b + f.fsmag * torch.sqrt(ten[i][j] ** 2 + stn[i][j] ** 2))) for j in (0, 1)] for i in (0, 1)]
l1, l2 = f.divergence(ten, stn, a_b); t2, s2 = f.strains(l1, l2); b1 = f.divergence(t2, s2, a_b)[0]
dh = f.dh2dx.abs() + f.dh1dy.abs()
for i in (196, 197, 198, 199, 200, 210):
    j = 245
    print(f"i{i} um {int(um[j,i])}: lap {fr.DT*lap[0,j,i]/x[0,j,i]:+.3f}  bih {-fr.DT*b1[0,j,i]/x[0,j,i]:+.3f}  |metric| x dx {float(dh[j,i]/f.dxuer[j,i]):.3f}  dyue {1/1e3*float(f.ex[j,i]/f.dxuer[j,i]):.1f}km dxun {float(f.ny[j,i]/max(f.dyunr[j,i],1e-12))/1e3:.1f}km  mq {float(f.mq[j,i])/1e6:.0f}km2")
cb = torch.nonzero((um > 0)).shape[0]
# the same at every ocean cell: the combined one-step factor, with and without the metric terms
for name in ("with metric", "no metric"):
    if name == "no metric": f.dh2dx.zero_(); f.dh1dy.zero_()
    a, _ = f(x, y, m); fac = (a / x.where(x != 0, torch.ones_like(x)))[0][um > 0]
    print(name, "checkerboard factor: min %.3f, cells < -0.2: %d, < 0: %d of %d" % (fac.min(), int((fac < -0.2).sum()), int((fac < 0).sum()), cb))
