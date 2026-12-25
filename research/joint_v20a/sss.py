"""v14b's test runs end on SSS: its growth at the failing cell, and over the ocean"""
import re, os, numpy as np, torch, fast, full, netCDF4
from pathlib import Path; full.npl.WEATHER_PATH = Path("/scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt"); torch.Tensor.pin_memory = lambda self, *a, **k: self
nat = full.nat; R = "/scratch/pawsey0364/txs156/OM2-emulator/native/"; P = R + "joint_v14b_test/pool/"; dev = torch.device("cpu"); grid, norm, step, ice, joint, *_ = full.build(dev); c = step.coupler; A = c.cell_area.double(); A = A / A.sum()
ix = {int(q): n for n, q in enumerate(np.asarray(grid.ocean_cells))}; g = netCDF4.Dataset(fast.baro.GRID); lat, lon = (np.ma.filled(g[k][:], 0).squeeze() for k in ("geolat_t", "geolon_t"))
for l in open(R + "logs/step_v14btest_55410665.log", errors="ignore"):
    m = re.match(r"POOL run (\d+) from ([\d-]+): (\d+) days, ran away \((\S+) (\S+) ranges beyond, cell \((\d+),(\d+)\)", l)
    if not m or int(m[1]) > 4: continue
    n, j, i = int(m[1]), int(m[6]), int(m[7]); q = ix[j * 360 + i]
    fs = sorted((int(re.search(r"_a(\d+)_", f)[1]), int(f[1:].split("_")[0]), f) for f in os.listdir(P) if re.search(rf"_e14_{n}\.pt$", f)); o = []
    print(f"SSS run {n} ({m[3]} d) at ({j},{i}) {lat[j, i]:.0f}N {lon[j, i] % 360:.0f}E, {float(joint.ht[q]):.0f} m deep, river {float(joint.river[q]):.0f}")
    for a, d, f in fs[::4] + fs[-1:]:
        s = torch.load(P + f, map_location="cpu", weights_only=False); sm, ss = norm.state(torch.tensor([d * 16 - 1])); z = c.at_ocean(s["last2"][:, 6:].float())[0].double(); x = z * ss[0] + sm[0]
        T = x[0] / (nat.CP0 * nat.RHO0 * joint.ht); S = x[1] / (nat.RHO0 * joint.ht); mS = sm[0, 1] / (nat.RHO0 * joint.ht); dS = x[3] - sm[0, 3]
        o.append(f"   d{a}: SSS {float(x[3, q]):.2f} (normal {float(sm[0, 3, q]):.2f}), column S {float(S[q]):.2f} ({float(mS[q]):.2f}), SST {float(x[2, q]):.1f} ({float(sm[0, 2, q]):.1f}); ocean mean SSS {float((dS * A).sum()):+.3f}, rms {float((dS ** 2 * A).sum() ** .5):.2f}; SST mean {float(((x[2] - sm[0, 2]) * A).sum()):+.3f}; cells |dSSS| > 3: {int((dS.abs() > 3).sum())}")
    print("\n".join(o), flush=True)
