"""The Arctic heat budget of pilot 2's 900-update network's free runs (test2_u00900_1981, ensemble mean) against
ACCESS-OM2 1981, from the saved monthly means: heat content H (J), the surface heat flux F the coupler gave (W; for
ACCESS-OM2, the flux MOM applied) and the transport implied, T = dH/dt - F (W): the network's transport, plus the
river-mouth and global-mean terms of the step. Regions by GEOGRAPHIC latitude/longitude (geolat_t/geolon_t)."""
import os, sys, glob, torch, numpy as np, xarray as xr
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
from Experiment import native_pool as pool
R = "/scratch/pawsey0364/txs156/OM2-emulator/native/freerun/"
# KAPPA: only the members of that dissipation strength (the sweeps run 8 strengths x 8 members)
keep = lambda f: "KAPPA" not in os.environ or abs(torch.load(f, weights_only=False)["dissipation"] - float(os.environ["KAPPA"])) < 1e-9
grid = nat.Grid(pool.MONTHLY_PATH, pool.WEATHER_PATH, pool.RESTORE_TARGET_PATH)
H_, W_ = grid.mask.shape; cells = np.asarray(grid.ocean_cells); A = grid.area
with xr.open_dataset(pool.GRID_PATH) as g:
    glat = g["geolat_t"].values.ravel()[cells]; glon = (g["geolon_t"].values.ravel()[cells] + 180) % 360 - 180
nlat = np.repeat(grid.latitude, W_)[cells]; nlon = (np.tile(grid.longitude, H_)[cells] + 180) % 360 - 180
acc = torch.load(R + "accessom2_1981_2005/accessom2.pt", weights_only=False)["monthly"][:12].numpy().astype(np.float64)
ms = sorted(glob.glob(R + os.environ.get("TEST", "test2_u00900_1981") + "/member_*.pt"))
emu = np.mean([torch.load(f, weights_only=False)["monthly"][:12].numpy().astype(np.float64) for f in ms if keep(f)], 0)
days = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]); dt = (days[:-1] + days[1:]) / 2 * 86400

# where the worst heat-column cells are, geographically (nominal 84-90N, 74-76W / 124W / 142W in the earlier reports)
dep = (emu[10, 0] - acc[10, 0]); top = np.argsort(-dep)[:10]
print("worst heat-column cells, month 11 (nominal lat,lon -> geographic lat,lon: departure GJ/m2, cell area km2):")
print("  " + "  ".join(f"{nlat[i]:.0f},{nlon[i]:.0f}->{glat[i]:.1f},{glon[i]:.1f}: {dep[i] / 1e9:+.1f}, {A[i] / 1e6:.0f}" for i in top))

arc = glat > 66
regions = {
    "Arctic >66N (all)": arc,
    "Canadian Archipelago/Baffin": arc & (glon > -130) & (glon < -60) & (glat < 84),
    "Hudson Bay": (glat > 50) & (glat <= 66) & (glon > -95) & (glon < -75),
    "Central Arctic >80N": glat > 80,
    "Nordic/Barents 66-80N 30W-60E": arc & (glat <= 80) & (glon > -30) & (glon < 60),
    "Kara/Siberian 66-80N 60E-180": arc & (glat <= 80) & (glon >= 60),
    "Beaufort/Chukchi 66-80N 180-130W": arc & (glat <= 80) & (glon <= -130),
    "Greenland side 66-80N 60W-30W": arc & (glat <= 80) & (glon >= -60) & (glon <= -30),
}
def budget(X, s):
    Hc = (X[:, 0, s] * A[s]).sum(-1)                       # J, monthly mean
    F = (X[:, 6, s] * A[s]).sum(-1)                        # W
    dH = np.diff(Hc) / dt                                  # W, between month means
    Fm = (F[:-1] * days[:-1] + F[1:] * days[1:]) / (days[:-1] + days[1:])
    return Hc, F, dH, dH - Fm
print("\nper region: area; Jan-Dec mean of dH/dt, F, T = dH/dt - F (TW), ACCESS-OM2 -> emulator, and the emulator minus ACCESS-OM2;"
      "\n  then the heat-content departure at month 12 (EJ) and how much of its growth since month 1 the extra F and extra T explain")
for name, s in regions.items():
    ha, fa, da, ta = budget(acc, s); he, fe, de, te = budget(emu, s)
    span = dt.sum()
    dF = ((fe - fa)[:-1] * days[:-1] + (fe - fa)[1:] * days[1:]) / (days[:-1] + days[1:])
    print(f"\n  {name}: {s.sum()} cells, {A[s].sum() / 1e12:.2f} Mkm2")
    print(f"    dH/dt {da.mean() / 1e12:+8.1f} -> {de.mean() / 1e12:+8.1f}   F {fa.mean() / 1e12:+8.1f} -> {fe.mean() / 1e12:+8.1f}"
          f"   T {ta.mean() / 1e12:+8.1f} -> {te.mean() / 1e12:+8.1f}   (TW)   emu-ACC: dH/dt {(de - da).mean() / 1e12:+.2f}, F {(fe - fa).mean() / 1e12:+.2f}, T {(te - ta).mean() / 1e12:+.2f}")
    growth = (he - ha)[-1] - (he - ha)[0]
    print(f"    H departure month1 {(he - ha)[0] / 1e18:+.2f} EJ, month12 {(he - ha)[-1] / 1e18:+.2f} EJ; growth {growth / 1e18:+.2f} EJ = "
          f"extra F {(dF * dt).sum() / 1e18:+.2f} + extra T {((te - ta) * dt).sum() / 1e18:+.2f} EJ")
    print("    by month (emu-ACC, TW):  F " + " ".join(f"{x / 1e12:+.1f}" for x in (fe - fa))
          + "\n                             T " + " ".join(f"{x / 1e12:+.1f}" for x in (te - ta)))
# SST and the flux under ice: is the extra heat getting in at the surface where ACCESS-OM2's SST is at freezing?
s = arc
cold = s & (acc[:, 2].min(0) < -1.5)
print(f"\nArctic cells at freezing in ACCESS-OM2 some month ({cold.sum()}): month 11 SST emu-ACC area mean "
      f"{((emu[10, 2] - acc[10, 2])[cold] * A[cold]).sum() / A[cold].sum():+.2f} degC; F emu-ACC annual mean "
      f"{((emu[:, 6] - acc[:, 6]).mean(0)[cold] * A[cold]).sum() / A[cold].sum():+.2f} W/m2")
print(f"global check: sum over all cells, T emu {budget(emu, np.ones_like(arc))[3].mean() / 1e12:+.1f} TW, ACC {budget(acc, np.ones_like(arc))[3].mean() / 1e12:+.1f} TW (should be ~0)")
