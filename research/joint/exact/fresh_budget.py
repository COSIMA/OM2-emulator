"""v4's freshwater rule against CICE: fresh_ai (cm/day of water) vs precip x aice - (0.917 dVi_thermo + 0.330 dVs_thermo)
per day, in cells with no dynamics this step (dvidtd = daidtd = 0, so the snow volume change is thermodynamic).
dVi_thermo = dvidtt; dVs_thermo = hs(k) - hs(k-1). Jan (output000) and Jul (output002) 1970."""
import glob
import numpy as np, netCDF4, torch
R = "/scratch/pawsey0364/txs156/OM2-emulator"
oc = np.flatnonzero(np.load(f"{R}/research/joint/vbound/tmask.npy").ravel())
atm = torch.load(f"{R}/ice/atm_1970.pt", weights_only=False, mmap=True)["records"]
rel = lambda e, y: np.sqrt((e ** 2).mean() / (y ** 2).mean())
for seg, k0 in (("output000", 30 * 16), ("output002", (181 + 10) * 16)):
    f = [p for p in sorted(glob.glob(f"{R}/rerun_step/{seg}/ice/OUTPUT/iceh_inst.*.nc")) if ".tmp" not in p][0]
    d = netCDF4.Dataset(f); d.set_auto_mask(False)
    seg_start = 0 if seg == "output000" else (31 + 28 + 31 + 30 + 31 + 30) * 16
    r0 = k0 - seg_start; n = 160
    def g(k, lag=0):
        x = np.asarray(d[k][r0 + lag:r0 + lag + n]).astype(np.float64).reshape(n, -1)[:, oc]
        return np.nan_to_num(np.where(np.abs(x) > 1e19, 0, x))
    y = g("fresh_ai_1")
    dvt, dvd, dad = g("dvidtt_1"), g("dvidtd_1"), g("daidtd_1")
    hs, hs0 = g("hs_1"), g("hs_1", -1)
    a, a0 = g("aice_1"), g("aice_1", -1)
    snoice, melts, frazil = g("snoice_1"), g("melts_1"), g("frazil_1")
    dvs = (hs - hs0) * 100 * 16                         # m per step -> cm/day
    for lag in (0, -1):
        rec = atm[(k0 + lag + np.arange(n)) // 2].float().numpy()
        rain, snow = rec[:, 7] / 10.0, rec[:, 8] / 10.0     # mm/day -> cm/day
        still = (dvd == 0) & (dad == 0) & ((a0 > 0) | (a > 0))
        for aname, aa in (("a_start", a0), ("a_end", a)):
            model = (rain + snow) * aa - (0.917 * dvt + 0.330 * dvs)
            e = (y - model)[still]
            m2 = model + 0.917 * snoice - 0.330 * snoice * 0.917 / 0.330 * 0      # placeholder
            print(f"{seg} rec lag {lag} {aname}: cells {still.sum()} budget rel {rel(e, y[still]):.3e}; mean resid {e.mean():.3g} cm/d")
        # snoice flooding: CICE fresh excludes the seawater frozen into snow ice? add 0.917*snoice back minus the snow it consumed
        aa = a0
        base = (rain + snow) * aa - (0.917 * dvt + 0.330 * dvs)
        X = np.stack([base[still], snoice[still], frazil[still], (rain * aa)[still], (snow * aa)[still]], -1)
        coef, *_ = np.linalg.lstsq(X, y[still], rcond=None)
        res = y[still] - X @ coef
        print(f"   fit y = c0 budget + c1 snoice + c2 frazil + c3 rain a + c4 snow a: {coef.round(4)} rel {rel(res, y[still]):.3e}")
    # the fitted form everywhere (for comparison)
    rec = atm[(k0 + np.arange(n)) // 2].float().numpy(); rain = rec[:, 7] / 10.0
    ice = (a > 0) | (a0 > 0) | (np.abs(y) > 0)
    fit = 0.917 * (g("meltt_1") + g("meltb_1") + g("meltl_1") - g("congel_1") - frazil) + 0.330 * melts + rain * a0
    print(f"{seg} fitted form (all ice cells): rel {rel((y - fit)[ice], y[ice]):.3e}; same on still cells: {rel((y - fit)[still], y[still]):.3e}")
