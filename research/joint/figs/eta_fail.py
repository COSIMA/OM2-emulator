"""v12's pool runs that ended on sea level: the cell's place, depth, ACCESS-OM2's range there, the emulator's and ACCESS's sea level over the run's saved states, and how wide the error is"""
import os, sys, re, glob, numpy as np, torch, netCDF4
R = "/scratch/pawsey0364/txs156/OM2-emulator/"; sys.path.insert(0, R + "research/joint_v12"); os.chdir(R + "research/joint_v12"); os.environ["MODE"] = "eval"
import full, fast; nat = full.nat
tm = np.flatnonzero(np.load("vbound/tmask.npy").ravel()); en = fast.EtaNorm("cpu")
with netCDF4.Dataset(R + "rerun_step/output000/ocean/ocean_grid.nc") as g: lat, lon, ht, ar = (np.ma.filled(g[k][:], 0).ravel()[tm] for k in ("geolat_t", "geolon_t", "ht", "area_t"))
sp = torch.load(nat.NATIVE_CACHE / "ugrid" / "cell_range_v7.pt", weights_only=False); wd = (sp["hi"] - sp["lo"])[6].double().clamp(min=1.0)
P = R + "native/joint_v12_pool/pool/"; files = os.listdir(P); ep = None; rows = []
for l in open(R + "native/logs/step_v12poolrun_55410665.log", errors="ignore"):
    m = re.search(r"POOL weights of epoch (\d+)", l); ep = int(m[1]) if m else ep
    m = re.match(r"POOL run (\d+) from ([\d-]+):? (\d+) days, ran away \((\S+) (\S+) ranges beyond, cell \((\d+),(\d+)\)", l)
    if m: rows.append((ep, int(m[1]), m[2], int(m[3]), m[4], int(m[6]), int(m[7])))
cells = {int(q): n for n, q in enumerate(tm)}; Y = {}
def acc(date):
    y = int(str(np.datetime64("1970-01-01") + np.timedelta64(date - 1, "D"))[:4])
    if y not in Y: Y[y] = torch.load(nat.NATIVE_CACHE / "ugrid" / f"eta_{y}.pt", weights_only=False, mmap=True)["daily"]
    return Y[y][date - 1 - nat.year_start_step(y) // nat.STEPS_PER_DAY].double()
dep = {"eta": [], "uv": []}
for e, n, s, L, v, j, i in rows:
    q = cells[j * 360 + i]; dep["eta" if v == "eta" else "uv"].append(ht[q])
    if v != "eta": continue
    out = []; last = None
    for f in files:
        m = re.match(rf"d(\d+)_a(\d+)_e\d+_{n}(_pre)?\.pt$", f)
        if m and str(np.datetime64("1970-01-01") + np.timedelta64(int(m[1]) - int(m[2]), "D")) in (s, str(np.datetime64(s) - 1), str(np.datetime64(s) + 1)): out.append((int(m[2]), int(m[1]), f))
    ser = ""; ext = ""
    for a, d, f in sorted(out)[:: max(1, len(out) // 7)] + sorted(out)[-1:]:
        z = torch.load(P + f, map_location="cpu", weights_only=False)["eta2"][0, 1].float().flatten()[tm].double(); em, es = en.stats(torch.tensor([d * nat.STEPS_PER_DAY - 1])); x = z * es[0] + em[0]; o = acc(d); ser += f" d{a}:{float(x[q] - o[q]):+.2f}"; last = x - o
    if last is not None:
        arctic = lat > 66; sh = arctic & (ht < 200); dp = arctic & (ht > 1000); w = lambda k: float((last.numpy()[k] * ar[k]).sum() / ar[k].sum())
        near = (np.abs(lat - lat[q]) < 3) & (np.abs((lon - lon[q] + 180) % 360 - 180) < 8); ext = f"| last: around it {w(near):+.2f}, Arctic shelf {w(sh):+.2f}, Arctic deep {w(dp):+.2f}, all |err|>0.5 m: {int((last.abs() > .5).sum())} cells (median depth {np.median(ht[(last.abs() > .5).numpy()]) if (last.abs() > .5).any() else 0:.0f} m)"
    print(f"e{e} run{n} {L}d ({j},{i}) {lat[q]:.0f}N {lon[q] % 360:.0f}E depth {ht[q]:.0f} m, range {float(wd[q] * en.stats(torch.tensor([16]))[1][0][q]):.2f} m | error (m){ser} {ext}", flush=True)
for k, x in dep.items(): x = np.array(x); print(f"DEPTH {k}: n {len(x)}, <50 m {(x < 50).sum()}, 50-200 {((x >= 50) & (x < 200)).sum()}, 200-1000 {((x >= 200) & (x < 1000)).sum()}, >1000 {(x >= 1000).sum()}; median {np.median(x):.0f}")
