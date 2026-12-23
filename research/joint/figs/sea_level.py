"""Global-mean steric sea level and GMSL of a joint test free run (RUN/free_test.pt) against ACCESS-OM2, monthly.
ACCESS-OM2: steric = -(1/(rho0 A)) sum (rho - rho_first) dz dA from ocean_month.nc's in-situ rho (Greatbatch's global term
  for a volume-conserving model); GMSL = eta_global + steric.
Emulator: it has column heat and salt only. Its heat error (emulator - ACCESS-OM2, that month) is put into ACCESS-OM2's
  temperature profile under an ASSUMED depth distribution (uniform | top 700 m | below 700 m), density by TEOS-10; its
  salt error by the haline contraction, linear. eta: ACCESS-OM2's, less the water in the emulator's extra ice and snow.
The same method on ACCESS-OM2's own heat change since the first month tests it against the true steric.
usage: PYTHONPATH=<dir with gsw> python sea_level.py RUN_DIR OUT_DIR"""
import sys, pathlib
from multiprocessing import Pool
import numpy as np, torch, netCDF4 as nc
import gsw
R = "/scratch/pawsey0364/txs156/OM2-emulator"
RHO0, CP = 1035.0, 3992.10322329649
run, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
f = torch.load(run / "free_test.pt", map_location="cpu", weights_only=False)
keep = {m: x.numpy().astype(float) for m, x in f["monthly"] if torch.isfinite(x).all()}
months = list(keep)
cells = torch.load(f"{R}/ice/ice_year_1970.pt", weights_only=False, mmap=True)["cells"].numpy()
with nc.Dataset(f"{R}/data/ryf9091_ocean/ocean_grid.nc") as d:
    area = np.asarray(d["area_t"][:], float).ravel()[cells]; lat = np.asarray(d["geolat_t"][:], float).ravel()[cells]
A = area.sum()
CASES = ("uniform", "top700", "below700")

def load(m):
    with nc.Dataset(f"{R}/rerun/{m[:4]}/ocean/ocean_month.nc") as d:
        k = int(m[5:]) - 1
        g = lambda v: np.ma.filled(d[v][k].astype(float), np.nan).reshape(50, -1)[:, cells]
        z = np.asarray(d["st_ocean"][:], float)
        return g("rho"), g("dht"), g("temp") - 273.15, g("salt"), z      # temp is stored in K
def weight(case, z, dz):
    wet = np.isfinite(dz); zz = z[:, None]
    w = wet * {"uniform": np.ones_like(zz), "top700": zz <= 700, "below700": zz > 700}[case]
    w = np.where(w.any(0), w, wet)                         # columns shallower than 700 m: uniform
    return w.astype(float)
def steric_change(T, Sp, dz, p, w, dH, dS):
    """global-mean steric (m) of adding dH (J/m2) with depth weight w and dS (g/m2), to profiles T, Sp"""
    dzz = np.nan_to_num(dz); SA = Sp * 35.16504 / 35
    dT = w * (dH / (RHO0 * CP * (w * dzz).sum(0)))
    hot = np.nansum((np.abs(dT) > 10) * dzz * area) / (dzz * area).sum()
    th = -np.nansum((gsw.rho(SA, T + dT, p) - gsw.rho(SA, T, p)) * dzz, 0) / RHO0
    beta = np.nansum(gsw.beta(SA, T, p) * dzz, 0) / dzz.sum(0)
    ha = -beta * (dS / 1000) * (35.16504 / 35) / RHO0 * 1000       # dS psu kg/m2 = g/m2
    return (th * area).sum() / A, (ha * area).sum() / A, hot
def one(m):
    rho, dz, T, Sp, z = load(m); x = keep[m]; p = gsw.p_from_z(-z[:, None], lat[None])
    res = {"sumrho": np.nansum(rho * dz * area), "vol": np.nansum(dz * area)}
    res["eos_bias"] = float(np.nanmean(gsw.rho(Sp * 35.16504 / 35, T, p) - rho))
    res["H"] = np.nansum(T * dz, 0) * RHO0 * CP; res["S"] = np.nansum(Sp * dz, 0) * RHO0
    res["Hcheck"] = ((x[12] - res["H"]) * area).sum() / A / 1e9
    for c in CASES:
        res[c] = steric_change(T, Sp, dz, p, weight(c, z, dz), x[0] - x[12], x[1] - x[13])
    _, dz0, T0, S0, _ = BASE
    for c in CASES:
        res["test_" + c] = steric_change(T0, S0, dz0, p, weight(c, z, dz0), res["H"] - H0, res["S"] - SS0)
    i = lambda a, b: ((917 * x[a] + 330 * x[b]) * area).sum() / A / RHO0           # ice + snow as water, m
    res["ice_emu"], res["ice_acc"] = i(7, 8), i(10, 11)
    return res
BASE = load(months[0]); H0 = np.nansum(BASE[2] * BASE[1], 0) * RHO0 * CP; SS0 = np.nansum(BASE[3] * BASE[1], 0) * RHO0
if __name__ == "__main__":
    with Pool(12) as pool: r = pool.map(one, months, chunksize=2)
    g = lambda k: np.array([q[k] for q in r])
    eta = []
    for y in sorted({m[:4] for m in months}):
        with nc.Dataset(f"{R}/rerun/{y}/ocean/ocean_scalar.nc") as d:
            eta += [float(d["eta_global"][int(m[5:]) - 1, 0]) for m in months if m[:4] == y]
    eta = np.array(eta); rb = g("sumrho") / g("vol")
    st = (g("vol")[0] / A) * (rb[0] / rb - 1)                           # steric, m
    emu = {c: st + g(c)[:, 0] + g(c)[:, 1] for c in CASES}
    ice_e, ice_a = g("ice_emu"), g("ice_acc")
    eta_e = eta - (ice_e - ice_a)
    mm = lambda x: np.round(1000 * np.asarray(x), 2)
    print("EOS bias kg/m3", g("eos_bias")[[0, -1]], "heat check GJ/m2", g("Hcheck")[[0, 40, -1]])
    s = -(ice_a - ice_a.mean()); e = eta - eta.mean()
    print("eta vs -ice water (ACCESS): slope", (s @ e) / (s @ s), "r", np.corrcoef(s, e)[0, 1], "resid rms mm", 1000 * (e - s).std())
    for c in CASES:
        t = g("test_" + c); tt = t[:, 0] + t[:, 1]; an = lambda x: x[-12:].mean() - x[:12].mean()
        print(c, "TEST rms mm", 1000 * (tt - st).std(), "last-first 12-month true", 1000 * an(st), "method", 1000 * an(tt),
              "| emulator last thermo, halo mm", mm(g(c)[-1, :2]), "share of volume |dT|>10", g(c)[-1, 2])
    k = [0, 11, 23, 35, 47, 59, 71, 85]
    print([months[i] for i in k]); print("steric ACCESS", mm(st[k])); [print("steric emu", c, mm(emu[c][k])) for c in CASES]
    print("eta acc", mm(eta[k]), "eta emu", mm(eta_e[k]), "ice emu/acc", mm(ice_e[k]), mm(ice_a[k]))
    out.mkdir(exist_ok=True, parents=True)
    cols = [st, emu["uniform"], emu["top700"], emu["below700"], eta - eta[0], eta_e - eta_e[0]]
    cols += [eta - eta[0] + st] + [eta_e - eta_e[0] + emu[c] for c in CASES]
    head = "month,steric_access,steric_emu_uniform,steric_emu_top700,steric_emu_below700,eta_access,eta_emu_from_ice,gmsl_access,gmsl_emu_uniform,gmsl_emu_top700,gmsl_emu_below700"
    with open(out / "sea_level_mm.csv", "w") as h:
        h.write(head + "\n"); [h.write(m + "," + ",".join(f"{1000 * c[i]:.3f}" for c in cols) + "\n") for i, m in enumerate(months)]
