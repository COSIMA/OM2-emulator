exec(open("closures.py").read().split("# T1")[0])
fh = np.nan_to_num(g("fhocn_ai_1")); fz = np.nan_to_num(g("frzmlt_1"))
names = ["congel_1", "frazil_1", "snoice_1", "meltt_1", "meltb_1", "meltl_1", "melts_1"]
R = {k: np.nan_to_num(g(k)) / 100 / 86400 for k in names}          # m/s
a = aice
ice = a > 0.001
print("cells with ice:", ice.sum())
def fit(cols, labels, sel, tag):
    X = np.stack([c[sel] for c in cols], -1); y = fh[sel]
    coef, *_ = np.linalg.lstsq(X, y, rcond=None); res = y - X @ coef
    print(f"{tag}: rel rms resid {np.sqrt((res**2).mean() / (y**2).mean()):.3g}  " + " ".join(f"{l} {c:.4g}" for l, c in zip(labels, coef)))
L = 3.34e5 * 917
fit([fz, a * fz], ["frzmlt", "a*frzmlt"], ice, "frzmlt only")
fit([fz, a * fz] + [R[k] * L for k in names], ["frzmlt", "a*frzmlt"] + [k[:-2] for k in names], ice, "+ thermo rates x rho L")
fit([fz, a * fz, np.minimum(fz, 0), a * np.minimum(fz, 0), np.maximum(fz, 0), a * np.maximum(fz, 0)] + [R[k] * L for k in names],
    ["fz", "a fz", "fz-", "a fz-", "fz+", "a fz+"] + [k[:-2] for k in names], ice, "split +/- and rates")
melt = fz < 0
print("bounds where frzmlt<0 (melt potential): fraction with fhocn_ai < frzmlt:", (fh[ice & melt] < fz[ice & melt] - 1e-3).mean(),
      " fhocn_ai > 0:", (fh[ice & melt] > 1e-3).mean())
fr = fz > 0
print("where frzmlt>0: fhocn_ai pct 1/50/99", np.percentile(fh[ice & fr], [1, 50, 99]), " frzmlt", np.percentile(fz[ice & fr], [1, 50, 99]))
print("where frzmlt>0, fhocn_ai + frzmlt*(1-a)? rel:", np.sqrt(((fh + 0 * fz)[ice & fr] ** 2).mean()))
