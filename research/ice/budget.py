"""Per-step CICE budget checks, January 1970 (rerun_step/output000): conventions before any ingest or training.
A  ice volume change vs (dvidtt + dvidtd) x dt          (and which record pairs with which change)
B  dvidtt vs congel + frazil + snoice - meltt - meltb - meltl
C  ice -> ocean freshwater and salt vs the thermodynamic volume change (implied ice salinity)
D  coupling lag: CICE's fsalt_ai / fresh_ai / fhocn_ai at record k vs MOM's sfc_salt_flux_ice / melt at step k, k+-1
E  ice area: aice change vs (daidtt + daidtd) x dt"""
import numpy as np
import netCDF4 as nc
D = "/scratch/pawsey0364/txs156/OM2-emulator/rerun_step/output000"
ice = nc.Dataset(f"{D}/ice/OUTPUT/iceh_inst.1970-01.nc")
oc = nc.Dataset(f"{D}/ocean/ocean_step_flux__1970_01.nc")
K = slice(200, 440)                     # 15 days in January
DT = 5400.0
cmday = 0.01 / 86400.0                 # cm/day -> m/s
def r(v, k=K):
    return np.ma.filled(ice[v][k].astype(np.float64), 0.0)
tmask = ice["tmask"][:] > 0.5
lat = ice["TLAT"][:]
south = tmask & (lat < -50); north = tmask & (lat > 50)
def corr(a, b, sel):
    a, b = a[:, sel].ravel(), b[:, sel].ravel()
    ok = (a != 0) | (b != 0)
    a, b = a[ok], b[ok]
    s = (a * b).sum() / (b * b).sum()
    return f"corr {np.corrcoef(a, b)[0, 1]:.5f}, slope {s:.4f}, rms resid/rms {np.sqrt(np.mean((a - s * b) ** 2)) / np.sqrt(np.mean(a ** 2)):.2e}, n {ok.sum()}"
V = np.ma.filled(ice["vicen_1"][K.start - 1:K.stop + 1].astype(np.float64), 0.0).sum(1)       # m, records K.start-1 .. K.stop
tend = (r("dvidtt_1") + r("dvidtd_1")) * cmday * DT
for name, sel in (("south", south), ("north", north)):
    print(f"A volume {name}: dV(k-1->k) vs tend[k]: {corr(V[1:-1] - V[:-2], tend, sel)}", flush=True)
    print(f"A volume {name}: dV(k->k+1) vs tend[k]: {corr(V[2:] - V[1:-1], tend, sel)}", flush=True)
src = r("congel_1") + r("frazil_1") + r("snoice_1") - r("meltt_1") - r("meltb_1") - r("meltl_1")
for name, sel in (("south", south), ("north", north)):
    print(f"B dvidtt {name} vs congel+frazil+snoice-melts: {corr(r('dvidtt_1'), src, sel)}", flush=True)
A = np.ma.filled(ice["aice_1"][K.start - 1:K.stop + 1].astype(np.float64), 0.0)
atend = (r("daidtt_1") + r("daidtd_1")) * 0.01 / 86400.0 * DT
for name, sel in (("south", south),):
    print(f"E area {name}: dA(k-1->k) vs tend[k]: {corr(A[1:-1] - A[:-2], atend, sel)}", flush=True)
    print(f"E area {name}: dA(k->k+1) vs tend[k]: {corr(A[2:] - A[1:-1], atend, sel)}", flush=True)
growth = r("dvidtt_1") * cmday                                    # m/s of ice, cell mean
for name, sel in (("south", south), ("north", north)):
    print(f"C fsalt_ai {name} vs ice growth (slope = -rho_i S_ice / 1000 per m/s): {corr(r('fsalt_ai_1'), growth, sel)}", flush=True)
    print(f"C fresh_ai {name} (cm/day) vs dvidtt (cm/day): {corr(r('fresh_ai_1'), r('dvidtt_1'), sel)}", flush=True)
print("ocean flux vars:", [v for v in oc.variables if any(s in v for s in ("ice", "melt", "frazil", "salt"))], flush=True)
for ov, iv, f in (("sfc_salt_flux_ice", "fsalt_ai_1", 1.0), ("melt", "fresh_ai_1", 10.0 / 86400.0 * 1000 / 1000)):
    if ov not in oc.variables:
        continue
    for lag in (-1, 0, 1):
        o = np.ma.filled(oc[ov][K.start + lag:K.stop + lag].astype(np.float64), 0.0)
        print(f"D {ov}[k+{lag}] vs {iv}[k]: {corr(o, r(iv), tmask & (np.abs(lat) > 50))}", flush=True)
