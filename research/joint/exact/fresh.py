"""CICE's fresh_ai (cm/day) vs its thermodynamic mass changes (cm/day) and JRA55 rain, snow (atm_1970.pt, mm/day) x aice.
Jan (output000) and Jul (output002) 1970, 10 days each."""
import glob
import numpy as np, netCDF4, torch
R = "/scratch/pawsey0364/txs156/OM2-emulator"
oc = np.flatnonzero(np.load(f"{R}/research/joint/vbound/tmask.npy").ravel())
atm = torch.load(f"{R}/ice/atm_1970.pt", weights_only=False, mmap=True)["records"]
for seg, k0 in (("output000", 30 * 16), ("output002", (181 + 10) * 16)):
    f = [p for p in sorted(glob.glob(f"{R}/rerun_step/{seg}/ice/OUTPUT/iceh_inst.*.nc")) if ".tmp" not in p][0]
    d = netCDF4.Dataset(f); d.set_auto_mask(False)
    seg_start = 0 if seg == "output000" else (31 + 28 + 31 + 30 + 31 + 30) * 16
    r0 = k0 - seg_start; n = 160
    g = lambda k, r=r0: np.nan_to_num(np.where(np.abs(x := np.asarray(d[k][r:r + n]).astype(np.float64)) > 1e19, 0, x)).reshape(n, -1)[:, oc]
    y = g("fresh_ai_1")
    names = ["congel_1", "frazil_1", "snoice_1", "meltt_1", "meltb_1", "meltl_1", "melts_1"]
    X = {k[:-2]: g(k) for k in names}
    a_now, a_prev = g("aice_1"), g("aice_1", r0 - 1)
    rec = atm[(k0 + np.arange(n)) // 2].float().numpy()                       # (n, 9, N) record of step s
    rain, snow = rec[:, 7] / 10.0, rec[:, 8] / 10.0                            # mm/day -> cm/day
    ice = (a_now > 0) | (a_prev > 0) | (np.abs(y) > 0)
    def fit(cols, labels, tag):
        A = np.stack([c[ice] for c in cols], -1); b = y[ice]
        coef, *_ = np.linalg.lstsq(A, b, rcond=None); res = b - A @ coef
        print(f"  {tag}: rel resid {np.sqrt((res ** 2).mean() / (b ** 2).mean()):.2e}  " + " ".join(f"{l} {c:.4f}" for l, c in zip(labels, coef)))
    print(seg)
    base = [X[k] for k in X]; labs = list(X)
    fit(base, labs, "thermo only")
    fit(base + [rain * a_prev], labs + ["rain*a_prev"], "+ rain*a_prev")
    fit(base + [rain * a_now], labs + ["rain*a_now"], "+ rain*a_now")
    fit(base + [rain * a_prev, snow * a_prev], labs + ["rain*a_prev", "snow*a_prev"], "+ rain, snow *a_prev")
    # the fixed form: rhoi/rhow (melt - growth) + rhos/rhow melts + rain a_prev (rhoi 917, rhos 330)
    model = 0.917 * (X["meltt"] + X["meltb"] + X["meltl"] - X["congel"] - X["frazil"]) + 0.330 * X["melts"] + rain * a_prev
    e = (y - model)[ice]; print(f"  fixed form (snoice 0): rel resid {np.sqrt((e ** 2).mean() / (y[ice] ** 2).mean()):.2e}")
