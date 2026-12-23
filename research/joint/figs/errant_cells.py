"""where the cells beyond their own 1970-2003 spread are, day 35 of the new loss's 40-day training windows (epoch 16): by place, by ice cover, and what the errors look like"""
import glob, os, re, sys, numpy as np, torch
R = "/scratch/pawsey0364/txs156/OM2-emulator/"; sys.path.insert(0, R + "research/joint_v7"); os.chdir(R + "research/joint_v7"); os.environ["MODE"] = "eval"
import full, fast, netCDF4; nat = full.nat; L = lambda p, **k: torch.load(p, map_location="cpu", weights_only=False, **k)
N = nat.Normalisation(L(nat.NATIVE_CACHE / "normalisation.pt")); u = L(nat.NATIVE_CACHE / "ugrid" / "normalisation_u.pt"); N.state_mean[:, 4:6] = u["state_mean"].double(); N.state_var[:, 4:6] = u["state_var"].double(); N.state_std_floor[4:6] = u["state_std_floor"].double()
lim = L(nat.NATIVE_CACHE / "ugrid" / "cell_range_v7.pt")["range"].clamp_min(1); tm = np.flatnonzero(np.load("vbound/tmask.npy").ravel()); j, i = tm // 360, tm % 360
with netCDF4.Dataset(R + "rerun_step/output000/ocean/ocean_grid.nc") as g: print([k for k in g.variables][:14]); lat = np.asarray(g["geolat_t"][:]).ravel()[tm]; lon = np.asarray(g["geolon_t"][:]).ravel()[tm]; ht = np.asarray(g["ht"][:].filled(0)).ravel()[tm]
names = ("heat", "salt", "SST", "SSS", "u", "v"); tot = {}
for f in sorted(glob.glob(R + "native/joint_v6_wavelet_windows_016/diag_win*.pt")):
    w = int(re.findall(r"win(\d+)", f)[0]); D = L(f); rec = min(D, key=lambda r: abs(r["day"] - 34)); day = w + rec["day"] - (0 if D[0]["day"] == 18 else 0); y = 1970 + int(day / 365.2425)
    d0 = nat.year_start_step(y) // nat.STEPS_PER_DAY; T = L(R + f"native/ugrid/trainu_{y}.pt", mmap=True)["daily"]; best = min((-1, 0, 1), key=lambda s: float((T[min(max(day - d0 + s, 0), T.shape[0] - 1), 0] - rec["oc"][0]).abs().median())); t = T[min(max(day - d0 + best, 0), T.shape[0] - 1)].double()
    st = torch.tensor([day * nat.STEPS_PER_DAY + 8]); m, s = N.state(st); z = ((rec["oc"].double() - t) / s[0]).numpy(); bad = np.abs(z) > lim[:6].numpy(); k = np.flatnonzero(bad[2]); A = rec["ice"][:5].sum(0).numpy()
    e = (rec["oc"][2].double() - t[2]).numpy()
    print(np.datetime64("1970-01-01") + day, "cells beyond:", {n: int(b.sum()) for n, b in zip(names, bad)}, f"| SST: north of 60N {int((lat[k] > 60).sum())}, south of 50S {int((lat[k] < -50).sum())}, shallower than 50 m {int((ht[k] < 50).sum())}, emulator ice > 0.5 {int((A[k] > .5).sum())}, < 0.15 {int((A[k] < .15).sum())}, too warm {int((e[k] > 0).sum())}; error degC median {np.median(np.abs(e[k])) if len(k) else 0:.2f}, std there {np.median(s[0, 2].numpy()[k]) if len(k) else 0:.3f}; ACCESS SST there {np.median(t[2].numpy()[k]) if len(k) else 0:.2f}, emulator {np.median(rec['oc'][2].numpy()[k]) if len(k) else 0:.2f}", flush=True)
    for q in k: b = (int(lat[q] // 5 * 5), int(lon[q] // 20 * 20)); tot[b] = tot.get(b, 0) + 1
print("SST cells by 5 deg lat x 20 deg lon box:", sorted(tot.items(), key=lambda x: -x[1])[:14])
