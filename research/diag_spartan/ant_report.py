"""Side-by-side Antarctic ice report for 10-year free runs from 1980-04-01 (the fuller log), against ACCESS-OM2's 1980s:
Aug-Oct growth per unit ice area and area, December area and thickness, the February remnant (years 1-3), year-10
volumes, SSS and column-T drift per decade, the hottest SST. python ant_report.py LOG [LOG ...]"""
import os, re, sys, numpy as np
T = np.load(os.environ.get("DIAG_DIR", ".") + "/truth_series_1980s.npz")
def parse(f):
    L = open(f).read()
    ic = {int(m[1]): [float(m[2]), float(m[3]), float(m[4]), float(m[5])] for m in re.finditer(r"^ICE day (\d+) date \S+: N vol (\S+) ext \S+ area \S+ S vol (\S+) ext (\S+) area (\S+)", L, re.M)}
    g = {int(m[1]): float(m[2]) for m in re.finditer(r"^GROW day (\d+) \(km3/day\): N .*?\| S frazil \S+ basal asked \S+ kept \S+ snow-ice \S+ snow-cut \S+ thermo net (\S+)", L, re.M)}
    o = {int(m[1]): [float(m[2]), float(m[3])] for m in re.finditer(r"^OCN day (\d+): eta \S+ SST \S+ SSS (\S+) heat \S+ Tcol (\S+)", L, re.M)}
    mx = max([float(x) for x in re.findall(r"^WARN day \d+: max SST (\S+)", L, re.M)] or [np.nan])
    return ic, g, o, mx
mon = {"Aug": 4, "Sep": 5, "Oct": 6, "Dec": 8, "Feb": 10}
def mmean(series, b, ny=3):
    v = [series[d] for y in range(ny) for d in range((b + 12 * y) * 30 + 1, (b + 12 * y + 1) * 30 + 1) if d in series]
    return np.mean(v, 0) if v else np.full(4, np.nan)
def acc(key, b, ny=3):
    return np.mean([T[key][(b + 12 * y) * 30:(b + 12 * y + 1) * 30].mean() for y in range(ny)])
rows = [("ACCESS-OM2", None)] + [(f.split("long_")[-1].replace(".log", ""), parse(f)) for f in sys.argv[1:]]
hdr = "run".ljust(22) + "".join(f"{m} grow/area".rjust(14) for m in ("Aug", "Sep", "Oct")) + "  Aug-Oct area" + "  Dec area  Dec h" + "  Feb area  Feb h" + "  yr10 N vol  S vol" + "  SSS/dec  colT/dec  maxSST"
print(hdr)
for name, p in rows:
    if p is None:
        gr = [100 * acc("sthermo", mon[m]) / acc("sarea", mon[m]) / 1e3 for m in ("Aug", "Sep", "Oct")]
        ar = np.mean([acc("sarea", mon[m]) for m in ("Aug", "Sep", "Oct")])
        dA, dh = acc("sarea", 8), acc("svol", 8) / acc("sarea", 8); fA, fh = acc("sarea", 10), acc("svol", 10) / acc("sarea", 10)
        print(name.ljust(22) + "".join(f"{x:14.2f}" for x in gr) + f"{ar:14.1f}" + f"{dA:10.1f}{dh:7.2f}{fA:10.1f}{fh:7.2f}" + "   (max 35)  (max 16)")
        continue
    ic, g, o, mx = p
    gr = []
    for m in ("Aug", "Sep", "Oct"):
        b = mon[m]; e = mmean(ic, b); q = np.mean([g[d] for y in range(3) for d in range((b + 12 * y) * 30 + 1, (b + 12 * y + 1) * 30 + 1) if d in g] or [np.nan])
        gr.append(100 * q / max(e[3], 0.01) / 1e3)
    ar = np.mean([mmean(ic, mon[m])[3] for m in ("Aug", "Sep", "Oct")])
    d_, f_ = mmean(ic, 8), mmean(ic, 10)
    last = max(ic); days = np.array(sorted(o)); t = (days - 1) / 365.25; ov = np.array([o[d] for d in days])
    ps, pt = (np.polyfit(t, ov[:, k], 1)[0] * 10 for k in (0, 1))
    print(name.ljust(22) + "".join(f"{x:14.2f}" for x in gr) + f"{ar:14.1f}" + f"{d_[3]:10.1f}{d_[1] / max(d_[3], .01):7.2f}{f_[3]:10.1f}{f_[1] / max(f_[3], .01):7.2f}"
          + f"{ic[last][0]:12.1f}{ic[last][1]:7.1f}{ps:+9.3f}{pt:+10.3f}{mx:8.1f}" + ("" if last >= 3600 else f"  (only {last} days)"))
