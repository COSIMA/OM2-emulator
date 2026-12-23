import sys, torch
for run in sys.argv[1:]:
    ctl = torch.load(f"/scratch/pawsey0364/txs156/OM2-emulator/native/vt/vt_{run}_ctl.pt"); A = ctl["A"]
    for case in ("sss", "sst", "both"):
        o = torch.load(f"/scratch/pawsey0364/txs156/OM2-emulator/native/vt/vt_{run}_{case}.pt"); dx = o["x"] - ctl["x"]
        for nm, p in o["P"].items():
            wt = p * A; core = wt * (p > 0.5)
            m = lambda v: [float((dx[t, v] * core).sum() / core.sum()) for t in range(dx.shape[0])]
            sst, sss, tc, sc = m(0), m(1), m(2), m(3)
            def k(z): return f"{z[0]:+.2f} -> {z[-1]:+.2f}, rate {-(torch.log(torch.tensor(abs(z[-1]) / abs(z[0]))) / (len(z) - 1)).item():+.3f}/day" if abs(z[0]) > 0.01 else f"{z[-1]:+.3f} (from 0)"
            print(f"V {run} {case:4s} {nm:20s}: SST {k(sst)}; SSS {k(sss)}; column T {tc[-1]:+.4f} C; column S {sc[-1]:+.4f} psu")
