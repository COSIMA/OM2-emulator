"""persistence's score on pilot.validate's 8 starts (same metric): the baseline the emulator must beat"""
import torch
d = torch.load("/scratch/pawsey0364/txs156/OM2-emulator/ice/ice_year_1971.pt", weights_only=False, mmap=True)
st = torch.load("/scratch/pawsey0364/txs156/OM2-emulator/ice/stats_1970.pt")
a = d["area"].double(); wa = a / a.sum()
S = d["state"]; res = []
for d0 in range(20, 360, 43):
    k0 = d0 * 16 + 2
    start = S[k0 - 1].double()
    t = S[k0:k0 + 160].double().view(10, 16, 18, -1).mean(1)
    r = lambda x, y, s: (((x - y) / s).pow(2) * wa).sum(-1).sqrt()
    out = []
    for sl, c in ((slice(0, 5), 0), (slice(5, 10), 5), (slice(10, 15), 10)):
        out.append(r(start[sl].sum(0)[None], t[:, sl].sum(1), st["state_std"][c].double() * 5 ** 0.5))
    res.append(torch.stack(out, 1))
res = torch.stack(res).mean(0)
print("persistence: area d1 %.3f d5 %.3f d10 %.3f; volume d1 %.3f d5 %.3f d10 %.3f; snow d10 %.3f" % (
    res[0, 0], res[4, 0], res[9, 0], res[0, 1], res[4, 1], res[9, 1], res[9, 2]))
