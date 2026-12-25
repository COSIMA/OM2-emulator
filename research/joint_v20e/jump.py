"""the last days before v14's test runs ended on sea level: eta, the fast part, the depth-mean speed, at the failing cell (from the _pre states)"""
import re, os, numpy as np, torch, netCDF4, fast, full
nat = full.nat; R = "/scratch/pawsey0364/txs156/OM2-emulator/native/"; P = R + "joint_v14_test/pool/"; en = fast.EtaNorm("cpu"); ht, hu = (np.ma.filled(netCDF4.Dataset(fast.baro.GRID)[k][:], 0).squeeze() for k in ("ht", "hu"))
tm = np.flatnonzero(np.load("vbound/tmask.npy").ravel()); ix = {int(q): n for n, q in enumerate(tm)}
for l in open(R + "logs/step_v14test_55410665.log", errors="ignore"):
    m = re.match(r"POOL run (\d+) from ([\d-]+): (\d+) days, ran away \((\S+) (\S+) ranges beyond, cell \((\d+),(\d+)\)", l)
    if not m: continue
    n, j, i = int(m[1]), int(m[6]), int(m[7]); print(f"RUN {n} {m[3]} d {m[4]} {m[5]} at ({j},{i}) ht {ht[j, i]:.0f} hu {hu[max(j-1,0):j+1, i-1:i+1].ravel().round()}")
    fs = sorted((int(re.search(r"_a(\d+)_", f)[1]), int(f[1:].split("_")[0]), f) for f in os.listdir(P) if re.search(rf"_e14_{n}(_pre)?\.pt$", f))
    for a, d, f in fs[-6:]:
        s = torch.load(P + f, map_location="cpu", weights_only=False); em, es = en.stats(torch.tensor([d * 16 - 1])); e = float(s["eta2"][0, 1, j, i]) * float(es[0, ix[j * 360 + i]]); b, U, V = s["fast"].cpu().double()
        sp = (U ** 2 + V ** 2).sqrt() / 1035 / torch.from_numpy(hu).clamp_min(1); w = int(sp.argmax()); print(f"   day {a}: eta' {e:+.2f} m, fast {float(b[j, i]):+.2f} m; largest |fast| {float(b.abs().max()):.2f} m at {divmod(int(b.abs().argmax()), 360)}; depth-mean speed near {float(sp[max(j-2,0):j+2, i-2:i+2].max()):.2f} m/s, anywhere {float(sp.max()):.2f} at {divmod(w, 360)} ({hu[divmod(w, 360)]:.0f} m)")
