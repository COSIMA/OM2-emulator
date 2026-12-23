"""4. First-order upwind flux-form advection of total ice area and volume with CICE's corner velocities (face-normal
velocity = mean of the face's two corners; HTE, HTN face lengths; tarea) vs CICE's dynamic tendencies (daidtd, dvidtd),
per step, Jan and Jul 1970 days 30-31. Volume: transport only (ridging conserves it); area: transport + ridging."""
import numpy as np
from common import open_seg, reader
dt = 5400.0
for seg, lab in ((0, "Jan"), (2, "Jul")):
    d = open_seg(seg); K0, K1 = 30 * 16, 31 * 16; g = reader(d, K0, K1)
    HTE, HTN, ta = (np.asarray(d[k][:], float) for k in ("HTE", "HTN", "tarea"))
    u, v = np.nan_to_num(g("uvel_1", lag=-1)), np.nan_to_num(g("vvel_1", lag=-1))
    res = {}
    for qname, tname, scale in (("aice_1", "daidtd_1", 1 / 100 / 86400 * dt), ("hi_1", "dvidtd_1", 1 / 100 / 86400 * dt)):
        q = np.nan_to_num(g(qname, lag=-1))
        for vel_lag in (0,):
            ue = 0.5 * (u + np.concatenate([np.zeros_like(u[:, :1]), u[:, :-1]], 1))          # corners (j,i), (j-1,i)
            vn = 0.5 * (v + np.roll(v, 1, -1))                                              # corners (j,i), (j,i-1)
            qe = np.roll(q, -1, -1); qn = np.concatenate([q[:, 1:], np.zeros_like(q[:, :1])], 1)
            Fe = ue * HTE * dt * np.where(ue > 0, q, qe)
            Fn = vn * HTN * dt * np.where(vn > 0, q, qn); Fn[:, -1] = 0
            Fw = np.roll(Fe, 1, -1); Fs = np.concatenate([np.zeros_like(Fn[:, :1]), Fn[:, :-1]], 1)
            tend = (Fw - Fe + Fs - Fn) / ta
        truth = np.nan_to_num(g(tname)) * scale
        sel = (q > 1e-3) | (np.abs(truth) > 0)
        e = (tend - truth)[sel]
        res[qname] = (np.sqrt((e**2).mean() / (truth[sel]**2).mean()), np.corrcoef(tend[sel], truth[sel])[0, 1])
    print(f"{lab} (velocity of the step before): area rel rms err {res['aice_1'][0]:.3f} corr {res['aice_1'][1]:.3f};  volume rel rms err {res['hi_1'][0]:.3f} corr {res['hi_1'][1]:.3f}")
