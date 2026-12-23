"""the barotropic step on ACCESS-OM2's July 1990 winds (departures from the month's mean): daily-mean cell-to-cell noise and skill against ACCESS-OM2. argv: the code folder"""
import sys, time; sys.path.insert(0, sys.argv[1]); import numpy as np, torch, netCDF4, baro
baro.SHARP, baro.SHARP_UV = float(sys.argv[2]), float(sys.argv[3]); torch.set_num_threads(24); t0 = time.time(); B = baro.Barotropic("cpu"); O = "/scratch/pawsey0364/txs156/OM2-emulator/rerun/1990/ocean/"; n = 320
rd = lambda f, k: torch.from_numpy(np.ma.filled(netCDF4.Dataset(O + f)[k][:], 0).astype(np.float64)); a = lambda x: (x - x.mean(0))[:n]
tx, ty, q, e = (a(rd(f, k)) for f, k in (("ocean_step_flux__1990_07.nc", "tau_x"), ("ocean_step_flux__1990_07.nc", "tau_y"), ("ocean_step_flux__1990_07.nc", "pme_river"), ("ocean_step_snap__1990_07.nc", "eta_t")))
z = torch.zeros(1, 300, 360, dtype=torch.float64); s = (z, z, z); P = torch.empty_like(e)
for k in range(n): s = B(*s, tx[k:k + 1], ty[k:k + 1], q[k:k + 1] * 5400 / 1035); P[k] = s[0][0]
d = lambda x: x[128:].view(12, 16, 300, 360).mean(1); P, E = d(P), d(e); P, E = P - P.mean(0), E - E.mean(0); m = B.tm; r_ = torch.roll; w = m * r_(m, 1, 0) * r_(m, -1, 0) * r_(m, 1, 1) * r_(m, -1, 1); w[0] = 0; w[-1] = 0
hp = lambda x: x - 0.25 * (r_(x, 1, 1) + r_(x, -1, 1) + r_(x, 1, 2) + r_(x, -1, 2)); ht = torch.from_numpy(np.ma.filled(netCDF4.Dataset(baro.GRID)["ht"][:], 0)).squeeze(); lat = torch.from_numpy(np.ma.filled(netCDF4.Dataset(baro.GRID)["geolat_t"][:], 0)).squeeze()
for nm, k in (("all", ht > 0), ("shelf", (ht > 0) & (ht < 200)), ("Arctic shelf", (ht > 0) & (ht < 200) & (lat > 60)), ("> 1000 m", ht > 1000)):
    c = k & (w > 0); f = lambda x: float(hp(x)[:, c].pow(2).mean().sqrt()) * 100; g = lambda x: float(x[:, k].pow(2).mean().sqrt()) * 100
    print(f"NOISE b 1/{1 / max(baro.SHARP, 1e-9):.0f} uv 1/{1 / max(baro.SHARP_UV, 1e-9):.0f} {nm}: cell-to-cell {f(P):.3f} cm (ACCESS {f(E):.3f}); size {g(P):.2f} (ACCESS {g(E):.2f}), error {g(P - E):.2f} cm, explained {100 * (1 - (g(P - E) / g(E)) ** 2):.0f}%", flush=True)
print(f"NOISE {time.time() - t0:.0f} s")
