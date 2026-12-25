"""the twin runs side by side, epoch by epoch:  python3 compare.py JOBID"""
import glob, re, sys
L = "/scratch/pawsey0364/txs156/OM2-emulator/native/logs/step_v6%s_" + sys.argv[1] + ".log"
def read(t):
    T = "".join(open(f).read() for f in sorted(glob.glob(L.replace("_" + sys.argv[1], "*_" + sys.argv[1]) % t))); out = {}
    for e, d, r in re.findall(r"^TERMS epoch (\d+) day (\d+): (.*)$", T, re.M):
        v = [float(x) for x in re.findall(r"(?:CRPS|wavelet|x2) ([\d.]+|nan)", r)]; out.setdefault(int(e), {})[int(d)] = v
    for e, d, r in re.findall(r"^CHECK epoch (\d+) day (\d+): (.*)$", T, re.M):
        g = lambda key, n: float(re.search(re.escape(key) + r"[^;]*?\b" + n + r" ([\d.]+|nan|inf)", r).group(1))
        out.setdefault(int(e), {}).setdefault(int(d), [float("nan")] * 6)
        out[int(e)][int(d)] = out[int(e)][int(d)] + [g("along j, all:", "v"), g("along j, all:", "SST"), g("large scales x ACCESS:", "v"), g("spread / error:", "SST")]
    return out
a, b = read("wavelet"), read("oldloss")
print("new / old           ocean CRPS      ice CRPS        ocean wavelet   ice wavelet     v noise j       SST noise j     v large         SST spread/err")
for e in sorted(set(a) & set(b)):
    for d in (1, 10, 40):
        x, y = a[e][d], b[e][d]
        print(f"epoch {e:2d} day {d:2d}: " + "  ".join(f"{x[k]:6.3f}/{y[k]:6.3f} " for k in (0, 3, 1, 4, 6, 7, 8, 9) if k < min(len(x), len(y))))
