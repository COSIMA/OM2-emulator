"""Forcing-swap test: emulator free run from ACCESS-OM2's 2005-01-01 state with 2005-2010 forcing, against ACCESS-OM2
itself. Annual means and linear trends (per decade) of the global series. python swap_compare.py LOG [LOG ...]"""
import os, re, sys, numpy as np
T = np.load(os.environ.get("DIAG_DIR", ".") + "/truth_series_2005_2010.npz")
def series(log):
    o, ic = {}, {}
    for l in open(log):
        m = re.match(r"OCN day (\d+): eta (\S+) SST (\S+) SSS (\S+) heat \S+ Tcol (\S+) salt \S+ Scol (\S+)", l)
        if m: o[int(m[1])] = [float(x) for x in m.groups()[1:]]
        m = re.match(r"ICE day (\d+) date \S+: N vol (\S+) ext (\S+) area \S+ S vol (\S+) ext (\S+)", l)
        if m: ic[int(m[1])] = [float(x) for x in m.groups()[1:]]
    d = sorted(set(o) & set(ic)); a = np.array([o[k] + ic[k] for k in d])
    return np.array(d), a
names = ["eta", "SST", "SSS", "col T", "col S", "N vol", "N ext", "S vol", "S ext"]
tk = ["eta", "sst", "sss", "tcol", "scol", "nvol", "next", "svol", "sext"]
for log in sys.argv[1:]:
    d, a = series(log); n = len(d); t = (d - 1) / 365.25
    print(f"== {log.split('/')[-1]} ({n} days)")
    print(f"{'':7s} {'emu mean':>9s} {'ACC mean':>9s} {'emu trend/dec':>14s} {'ACC trend/dec':>14s}   annual means emu | ACCESS")
    for k, (nm, key) in enumerate(zip(names, tk)):
        e = a[:, k]; r = np.asarray(T[key], dtype=float)[d - 1]
        pe, pr = np.polyfit(t, e, 1)[0] * 10, np.polyfit(t, r, 1)[0] * 10
        ye = [e[(t >= y) & (t < y + 1)].mean() for y in range(int(t[-1]))]; yr = [r[(t >= y) & (t < y + 1)].mean() for y in range(int(t[-1]))]
        print(f"{nm:7s} {e.mean():9.4f} {r.mean():9.4f} {pe:+14.4f} {pr:+14.4f}   " + " ".join(f"{v:.3f}" for v in ye) + " | " + " ".join(f"{v:.3f}" for v in yr))
