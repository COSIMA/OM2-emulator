"""Arctic ice in a free run against CICE: monthly area and volume (>45N), the March / September split, and where it
goes (sectors), with the ocean's SST there against ACCESS-OM2's. RUN env (default joint_nomem_e3), test run."""
import os, numpy as np, torch, netCDF4
R = "/scratch/pawsey0364/txs156/OM2-emulator"
run = os.environ.get("RUN", "joint_nomem_e3")
f = torch.load(f"{R}/native/{run}/free_test.pt", weights_only=False)["monthly"]
with netCDF4.Dataset(f"{R}/rerun/1970/ocean/ocean_grid.nc") as d:
    d.set_auto_mask(False)
    ht, area, lat, lon = (np.asarray(d[k][:]) for k in ("ht", "area_t", "geolat_t", "geolon_t"))
ocean = np.isfinite(ht) & (ht > 0) & (ht < 1e19)
area, lat, lon = area[ocean], lat[ocean], (lon[ocean] + 360) % 360
arc = lat > 45
print(f"{run}: month  area emu/CICE (M km2)  volume emu/CICE (10^3 km3)  SST>66N emu/ACCESS")
m66 = lat > 66
for month, x in f:
    x = x.numpy().astype(np.float64)
    if month[5:] not in ("03", "09"):
        continue
    a = lambda c: (x[c][arc] * area[arc]).sum() / 1e12
    s = lambda c: (x[c][m66] * area[m66]).sum() / area[m66].sum()
    print(f"  {month}  {a(6):5.2f} / {a(9):5.2f}   {a(7):5.1f} / {a(10):5.1f}   {s(2):+.2f} / {s(14):+.2f}")
sectors = [("Barents/Kara 15-90E", (lon >= 15) & (lon < 90)), ("Siberian 90-180E", (lon >= 90) & (lon < 180)),
           ("Pacific/Beaufort 180-240E", (lon >= 180) & (lon < 240)), ("Canada/CAA 240-300E", (lon >= 240) & (lon < 300)),
           ("Greenland/Nordic 300-15E", (lon >= 300) | (lon < 15))]
for month in [m for m, _ in f if m[5:] == "03"][-1:] + [m for m, _ in f if m[5:] == "09"][-1:]:
    x = dict(f)[month].numpy().astype(np.float64)
    print(f"{month} by sector (>60N): area emu/CICE, mean thickness where ice emu/CICE (m), SST emu/ACCESS")
    for n, sm in sectors:
        m = sm & (lat > 60)
        ae, ac = (x[6][m] * area[m]).sum() / 1e12, (x[9][m] * area[m]).sum() / 1e12
        he = (x[7][m] * area[m]).sum() / max((x[6][m] * area[m]).sum(), 1)
        hc = (x[10][m] * area[m]).sum() / max((x[9][m] * area[m]).sum(), 1)
        s = (x[2][m] * area[m]).sum() / area[m].sum(); sa = (x[14][m] * area[m]).sum() / area[m].sum()
        print(f"  {n:26s} {ae:5.2f} / {ae and ac:5.2f}   {he:4.1f} / {hc:4.1f}   {s:+.2f} / {sa:+.2f}")
