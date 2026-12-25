import sys, time, numpy as np, torch, netCDF4 as nc
sys.path.insert(0, "."); import friction as fr
t0 = time.time(); f = fr.HorizontalFriction("cpu"); print("build %.1fs" % (time.time() - t0), {k: round(float(v), 3) for k, v in f.check.items()})
um = f.um; lat = torch.tensor(np.ma.filled(nc.Dataset(fr.GRID)["geolat_c"][:], 0))
print("lap visc m2/s: Jan median %.0f, max %.0f; biharm back median %.2e; ncar ok" % (f.lap_a[0][um > 0].median(), f.lap_a[0].max(), f.back_b[um > 0].median()))
d = nc.Dataset("/scratch/pawsey0364/txs156/OM2-emulator/rerun_step/output000/ocean/ocean_daily.nc"); keys = [k for k in d.variables if k in ("usurf", "vsurf", "u", "v")]; print("daily vars", keys)
u = torch.tensor(np.ma.filled(d["usurf"][0], 0)).double()[None] * um; v = torch.tensor(np.ma.filled(d["vsurf"][0], 0)).double()[None] * um
m = torch.zeros(1, dtype=torch.long)
du, dv = f.tendency(u, v, m); A = f.mq * 4
print("energy change (must be < 0): %.3e W-ish" % float(((u * du + v * dv) * A).sum()))
r = (fr.DT * torch.sqrt(du ** 2 + dv ** 2) / torch.sqrt(u ** 2 + v ** 2).clamp_min(1e-3))[0][um > 0]
print("real field, change per step / speed: median %.4f, 99%% %.4f, max %.3f" % (r.median(), r.quantile(0.99), r.max()))
ii, jj = torch.meshgrid(torch.arange(300), torch.arange(360), indexing="ij"); cb = ((-1.0) ** (ii + jj)).double()[None] * um * 0.1
for name, x in (("checkerboard", cb), ("2-cell stripes", ((-1.0) ** jj).double()[None] * um * 0.1)):
    a, b = f(x, torch.zeros_like(x), m); fac = (a / x.where(x != 0, torch.ones_like(x)))[0]
    for lo, hi in ((-90, -60), (-60, -20), (-20, 20), (20, 60), (60, 90)):
        s = (lat >= lo) & (lat < hi) & (um > 0) & (um.roll(1, 1) > 0) & (um.roll(-1, 1) > 0)
        print(f"  {name} {lo:+d}..{hi:+d}: one-step factor median {fac[s].median():.3f} (min {fac[s].min():.3f})")
g = torch.Generator().manual_seed(0); x, y = torch.randn(1, 300, 360, generator=g).double() * 0.5 * um, torch.randn(1, 300, 360, generator=g).double() * 0.5 * um
t0 = time.time(); mx = []
for k in range(2000):
    x, y = f(x, y, m)
    if k % 400 == 0 or k == 1999: mx.append(float(torch.sqrt(x ** 2 + y ** 2).max()))
print("noise 0.5 m/s, 2000 steps: max speed", ["%.3g" % q for q in mx], "finite", bool(torch.isfinite(x).all()), "%.1f ms/step" % ((time.time() - t0) / 2))
x, y = u.clone(), v.clone(); e0 = float(((x ** 2 + y ** 2) * A).sum())
for k in range(480): x, y = f(x, y, m)
print("real field, friction only, 30 days: kinetic energy kept %.3f; corr with start %.3f" % (float(((x ** 2 + y ** 2) * A).sum()) / e0, float((x * u + y * v).sum() / torch.sqrt((x * x + y * y).sum() * (u * u + v * v).sum()))))
