"""1. CICE's new ice in open water (add_new_ice) from frzmlt: volume and area. Jan 1970 days 30-33."""
import numpy as np
from common import open_seg, reader
d = open_seg(0); K0, K1 = 30 * 16, 33 * 16; g = reader(d, K0, K1)
dt = 5400.0
fz = np.nan_to_num(g("frzmlt_1")); fr = np.nan_to_num(g("frazil_1")) / 100 / 86400 * dt     # m of ice per step (grid mean)
a_prev = np.nan_to_num(g("aice_1", lag=-1)); dat = np.nan_to_num(g("daidtt_1")) / 100 / 86400 * dt
ai_n = [np.nan_to_num(g("aicen_1", c)) for c in range(5)]; ai_np = [np.nan_to_num(g("aicen_1", c, lag=-1)) for c in range(5)]
sel = fz > 1.0
E = fz[sel] * dt / np.where(fr[sel] > 0, fr[sel], np.nan)                                   # J per m3 of new ice
print(f"cells frzmlt>1 W/m2: {sel.sum()}; frazil>0 there: {(fr[sel] > 0).mean():.3f}")
print(f"effective energy per m3: median {np.nanmedian(E):.4g}, p5 {np.nanpercentile(E, 5):.4g}, p95 {np.nanpercentile(E, 95):.4g} (rhoi L = {917 * 3.34e5:.4g})")
for name, Ev in (("rhoi L", 917 * 3.34e5), ("fitted median", np.nanmedian(E))):
    vnew = fz * dt / Ev
    e = (vnew - fr)[sel]; print(f"  vnew = frzmlt dt / ({name}): rel rms err {np.sqrt((e**2).mean() / (fr[sel]**2).mean()):.3g}")
Ev = np.nanmedian(E); vnew = fz * dt / Ev
# area: CICE add_new_ice: hi0new = max(vnew / aice0, hfrazilmin); anew = vnew / hi0new; aice0 = open water
for lab, a0 in (("1 - aice prev", 1 - a_prev),):
    a0 = np.clip(a0, 0, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        hnew = np.maximum(np.where(a0 > 0, vnew / a0, np.inf), 0.05)
        anew = np.where(a0 > 0, vnew / hnew, 0.0)
    da1 = (ai_n[0] - ai_np[0])          # category-1 area change (thermo + dyn); use thermo total instead:
    s2 = sel & (np.nan_to_num(g("meltl_1")) == 0)
    e = (anew - dat)[s2]
    print(f"  anew vs daidtt ({lab}): rel rms err {np.sqrt((e**2).mean() / (dat[s2]**2).mean()):.3g}, corr {np.corrcoef(anew[s2], dat[s2])[0, 1]:.4f}, n {s2.sum()}")
    # where vnew/a0 < hfrazilmin vs not
    thin = s2 & (np.where(a0 > 0, vnew / np.maximum(a0, 1e-12), 0) < 0.05)
    e2 = (anew - dat)[thin]; print(f"   of which thin (h=hfrazilmin) cells n {thin.sum()}: rel rms {np.sqrt((e2**2).mean() / (dat[thin]**2).mean()):.3g}")
