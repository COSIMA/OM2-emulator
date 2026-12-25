import sys, numpy as np, torch, netCDF4 as nc
sys.path.insert(0, "."); import friction as fr
f = fr.HorizontalFriction("cpu"); g = nc.Dataset(fr.GRID); um = f.um
lat, lon = (torch.tensor(np.ma.filled(g[k][:], 0)) for k in ("geolat_c", "geolon_c")); kmu = np.ma.filled(g["kmu"][:], 0); dxu = np.ma.filled(g["dxu"][:], 0); dyu = np.ma.filled(g["dyu"][:], 0)
ii, jj = torch.meshgrid(torch.arange(300), torch.arange(360), indexing="ij"); m = torch.zeros(1, dtype=torch.long)
for nm, (x, y) in {"cb-u": (((-1.0) ** (ii + jj)).double()[None] * um * 0.1, 0 * um[None]), "cb-v": (0 * um[None], ((-1.0) ** (ii + jj)).double()[None] * um * 0.1)}.items():
    a, b = f(x, y, m); q = x if nm == "cb-u" else y; o = a if nm == "cb-u" else b
    fac = (o / q.where(q != 0, torch.ones_like(q)))[0] * um
    bad = torch.nonzero((fac < -0.2) & (um > 0))
    print(nm, "cells with factor < -0.2:", len(bad), "| < -1:", int(((fac < -1) & (um > 0)).sum()))
    for j, i in bad[:12].tolist():
        nb = "".join("L" if um[jj_, ii_ % 360] == 0 else "o" for jj_, ii_ in ((j, i - 1), (j, i + 1), (j - 1, i), (min(j + 1, 299), i)))
        print(f"  j{j} i{i} lat {lat[j,i]:.1f} lon {lon[j,i]:.1f} fac {fac[j,i]:.2f} kmu {kmu[j,i]} dxu {dxu[j,i]/1e3:.0f}km dyu {dyu[j,i]/1e3:.0f}km  1/dxuer {1/f.dxuer[j,i]/1e3:.0f} 1/dyunr {1/max(f.dyunr[j,i],1e-12)/1e3:.0f} lapA {f.lap_a[0,j,i]:.0f} crit_b/back_b {f.crit_b[j,i]/max(f.back_b[j,i],1):.2f} W-E-S-N {nb}")
