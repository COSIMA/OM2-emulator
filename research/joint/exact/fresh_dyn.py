"""v4's freshwater rule in moving ice. CICE writes no dynamic/thermo split of snow (no dvsdtd/dvsdtt in iceh_inst), so:
1) in cells without dynamics fit CICE's thermodynamic snow change dhs = c_s snow a + c_m melts + c_i snoice (+ const);
2) use that derived dVs_thermo everywhere: the mass budget (rain + snow) a - (0.917 dvidtt + 0.330 dVs_th) over all ice
   cells, split still / moving; 3) regress the moving cells' residual on a ridging snow-dump proxy."""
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
    y = g("fresh_ai_1"); dvt, dvd, dad = g("dvidtt_1"), g("dvidtd_1"), g("daidtd_1")
    hs, hs0 = g("hs_1"), g("hs_1", -1); a, a0 = g("aice_1"), g("aice_1", -1)
    melts, snoice = g("melts_1"), g("snoice_1")
    rec = atm[(k0 + np.arange(n)) // 2].float().numpy(); rain, snow = rec[:, 7] / 10.0, rec[:, 8] / 10.0
    dhs = (hs - hs0) * 100 * 16                                    # cm/day of snow depth (grid mean)
    ice = (a0 > 0) | (a > 0) | (np.abs(y) > 0)
    still = ice & (dvd == 0) & (dad == 0); moving = ice & ~still
    X = np.stack([snow * a0, melts, snoice], -1)
    c, *_ = np.linalg.lstsq(X[still], dhs[still], rcond=None)
    print(f"{seg}: cells still {still.sum()} moving {moving.sum()}; snow thermo fit dhs = {c[0]:.4f} snow*a + {c[1]:.4f} melts + {c[2]:.4f} snoice, rel {rel(dhs[still] - X[still] @ c, dhs[still]):.3e} (expect 1/0.330 = 3.030, -1, -rhoi/rhos...)")
    dvs_th = X @ c
    model = (rain + snow) * a0 - (0.917 * dvt + 0.330 * dvs_th)
    for name, m in (("all", ice), ("still", still), ("moving", moving)):
        print(f"   budget (derived snow thermo) {name}: rel {rel((y - model)[m], y[m]):.3e}  share of sum sq err {((y - model)[m] ** 2).sum() / ((y - model)[ice] ** 2).sum():.2f}")
    # ridging snow dump proxy: CICE dumps (1 - fsnowrdg) = 0.5 of the snow on ridging ice; ridging where area closes
    hsi = np.where(a0 > 0, hs0 / np.maximum(a0, 1e-6), 0) * 100        # cm snow on the ice
    close = np.maximum(-dad, 0) / 100 * 16 / 16                          # area fraction lost per step (daidtd %/day -> fraction per day) /16 steps... in per day
    proxy = 0.330 * 0.5 * hsi * np.maximum(-dad, 0) / 100                 # cm/day water
    res = (y - model)[moving]
    A = np.stack([proxy[moving], np.ones(moving.sum())], -1)
    cc, *_ = np.linalg.lstsq(A, res, rcond=None)
    r2 = 1 - ((res - A @ cc) ** 2).sum() / ((res - res.mean()) ** 2).sum()
    print(f"   moving residual vs dump proxy: coef {cc[0]:.3f} const {cc[1]:.2e} R2 {r2:.3f}; with proxy rel {rel(res - A @ cc, y[moving]):.3e}")
    print(f"   moving residual mean {res.mean():.3e} cm/d, fresh mean {y[moving].mean():.3e}")
    dyn_s = dhs - dvs_th                                                  # derived dynamic snow change (cm/day snow)
    conv = moving & (dad < 0)                                             # converging (area closing): ridging
    for nm, p in (("dynamic snow change", dyn_s), ("snow on closing ice x area closed", hsi * np.maximum(-dad, 0) / 100),
                  ("dvidtd", dvd)):
        A = np.stack([p[moving], np.ones(moving.sum())], -1); cc, *_ = np.linalg.lstsq(A, res, rcond=None)
        r2 = 1 - ((res - A @ cc) ** 2).sum() / ((res - res.mean()) ** 2).sum()
        print(f"   residual ~ {nm}: coef {cc[0]:.4f} R2 {r2:.3f}")
    print(f"   residual in converging cells: mean {(y - model)[conv].mean():.3e}, rel {rel((y - model)[conv], y[conv]):.3e} ({conv.sum()} cells); diverging/advecting: rel {rel((y - model)[moving & ~conv], y[moving & ~conv]):.3e}")
    big = moving & (np.abs(y - model) > 5 * np.abs(y - model)[moving].std())
    print(f"   large-residual moving cells {big.sum()}: aice median {np.median(a[big]):.3f}, hs median {np.median(hs[big]):.3f}, frac converging {conv[big].mean():.2f}, share sq err {((y - model)[big] ** 2).sum() / ((y - model)[moving] ** 2).sum():.2f}")
