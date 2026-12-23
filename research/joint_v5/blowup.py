"""where a free run's blow-up begins: python blowup.py RUN LABEL: the last 20 days, each field's largest |z| and the suspect cell's history"""
import sys, numpy as np, torch, netCDF4
from scipy.ndimage import distance_transform_cdt
R = "/scratch/pawsey0364/txs156/OM2-emulator/"; run, lab = sys.argv[1:3]
tm = np.load(R + "research/joint_v5/vbound/tmask.npy").astype(bool); c = np.flatnonzero(tm.ravel()); um = torch.load(R + "research/joint_v5/vbound/velocity_stats_u.pt", weights_only=False)["umask"].numpy()
dist = distance_transform_cdt(np.concatenate([tm] * 3, 1), "chessboard")[:, 360:720].ravel()[c]
with netCDF4.Dataset(R + "rerun_step/output000/ocean/ocean_grid.nc") as g: lat = np.ma.filled(g["geolat_t"][:], np.nan).ravel()[c]; lon = np.ma.filled(g["geolon_t"][:], np.nan).ravel()[c]; ht = np.ma.filled(g["ht"][:], 0).ravel()[c]
D = torch.load(R + f"native/{run}/diag_{lab}.pt", weights_only=False); nm = ["heat", "salt", "SST", "SSS", "u", "v"]
at = lambda k: f"({c[k] // 360},{c[k] % 360}; {lat[k]:.0f}N {lon[k]:.0f}E, {dist[k]} from land, {ht[k]:.0f} m)"
last = None
for d in D:
    z, oc, ice = d["z"].numpy(), d["oc"].numpy(), d["ice"].numpy()
    if not np.isfinite(z).all():
        print("day", d["day"], "non-finite cells", int((~np.isfinite(z)).any(0).sum())); break
    last = d; k = np.abs(z).argmax(1); print("day", d["day"], "; ".join(f"{nm[v]} {z[v, k[v]]:.0f} = {oc[v, k[v]]:.3g} {at(k[v])}" for v in range(6)))
z = last["z"].numpy(); k = int(np.abs(z[4:]).max(0).argmax())
print("suspect cell", at(k), "corner wet" if um[k] else "corner land"); print(" day: SST SSS u v (daily means) | ice area, volume, u, v")
for d in D:
    o, i = d["oc"].numpy()[:, k], d["ice"].numpy()[:, k]; print(" ", d["day"], " ".join(f"{x:.3g}" for x in o[2:]), "|", f"{i[:5].sum():.2f} {i[5:10].sum():.2f} {i[16]:.3g} {i[17]:.3g}")
big = np.abs(last["oc"].numpy()[4:]).max(0); j = np.argsort(-big)[:12]; print("fastest cells then:", "; ".join(f"{big[q]:.1f} m/s {at(q)}" for q in j))
