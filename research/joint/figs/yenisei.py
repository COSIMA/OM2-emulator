"""the corner where v7's free runs end (73N 79E, by the Yenisei and the fold): ACCESS-OM2's own numbers, the river's water and the mouth mask, the emulator's columns over the control run's last 20 days"""
import os, sys, numpy as np, torch
R = "/scratch/pawsey0364/txs156/OM2-emulator/"; sys.path.insert(0, R + "research/joint_v7"); os.chdir(R + "research/joint_v7"); os.environ["MODE"] = "eval"
import full, netCDF4; nat = full.nat; L = lambda p, **k: torch.load(p, map_location="cpu", weights_only=False, **k)
N = nat.Normalisation(L(nat.NATIVE_CACHE / "normalisation.pt")); tm = np.load("vbound/tmask.npy").astype(bool); oc = np.flatnonzero(tm.ravel()); at = {int(q): k for k, q in enumerate(oc)}
with netCDF4.Dataset(R + "rerun_step/output000/ocean/ocean_grid.nc") as g: ht = np.asarray(g["ht"][:].filled(0)).ravel(); hu = np.asarray(g["hu"][:].filled(0)).ravel() if "hu" in g.variables else None
um = np.zeros(tm.size); um[oc] = L("vbound/velocity_stats_u.pt")["umask"].numpy()
print("depth m (rows 299 down to 293, columns 330-342; . = land; * = wet corner)")
for j in range(299, 292, -1): print(j, " ".join((f"{ht[j * 360 + i]:4.0f}" + ("*" if um[j * 360 + i] else " ")) if tm[j, i] else "   . " for i in range(330, 343)), "  | mirror side", " ".join((f"{ht[j * 360 + i]:4.0f}" + ("*" if um[j * 360 + i] else " ")) if tm[j, i] else "   . " for i in range(17, 30)))
year = torch.arange(0, 365 * 16, 80); Fm = N.flux(year); day = lambda s: int((np.datetime64(s) - np.datetime64("1970-01-01")).astype(int))
from Experiment import native
class C: pass
c = C(); c.normalisation = N; c.device = "cpu"
try:
    import train; grid, norm, step, *_ = full.build(torch.device("cpu")); mouth = step.mouth.numpy()
except Exception as e: print("mouth mask:", e); mouth = np.full(len(oc), np.nan)
T = L(R + "native/ugrid/trainu_1990.pt", mmap=True)["daily"]; U = [L(R + f"native/ugrid/trainu_{y}.pt", mmap=True)["daily"] for y in (1975, 1990, 2000)]
D = {r: L(R + f"native/joint_v7_{r}_free_013/diag_control.pt") for r in ("large", "without")}; d0 = day("1990-05-01") - day("1990-01-01")
cells = [(298, 336), (298, 337), (298, 338), (299, 336), (299, 337), (299, 338), (299, 339), (299, 20), (299, 21), (299, 22), (297, 337), (297, 338), (296, 338)]
for j, i in cells:
    if j * 360 + i not in at: print((j, i), "land"); continue
    k = at[j * 360 + i]; h = ht[j * 360 + i]; r = 1035 * h; sp = np.concatenate([torch.hypot(q[:, 4, k], q[:, 5, k]).numpy() for q in U])
    print(f"({j},{i}) {h:.0f} m mouth {mouth[k]:.0f} | river+rain mean {1e6 * float(Fm[:, 1, k].mean()):.0f}, largest {1e6 * float(Fm[:, 1, k].max()):.0f} mg/m2/s; heat flux mean {float(Fm[:, 0, k].mean()):.0f} W/m2 | ACCESS speed 99% {np.percentile(sp, 99):.2f} max {sp.max():.2f} m/s; column mean salinity min {min(float(q[:, 1, k].min()) for q in U) / r:.1f} max {max(float(q[:, 1, k].max()) for q in U) / r:.1f}")
    for n, d in D.items():
        a = d[0]; b = [x for x in d if torch.isfinite(x["oc"][:, k]).all()][-1]; f = lambda x: f"day {x['day'] + 1}: mean salinity {float(x['oc'][1, k]) / r:.1f}, mean temp {float(x['oc'][0, k]) / r / 3992:.1f}, SSS {float(x['oc'][3, k]):.1f}, u {float(x['oc'][4, k]):+.2f} v {float(x['oc'][5, k]):+.2f}"
        q = T[min(d0 + b["day"], 364), :, k]; print(f"     {n:8s}", f(a), "->", f(b), f"| ACCESS {float(q[1]) / r:.1f}, {float(q[0]) / r / 3992:.1f}, {float(q[3]):.1f}, {float(q[4]):+.2f} {float(q[5]):+.2f}")
