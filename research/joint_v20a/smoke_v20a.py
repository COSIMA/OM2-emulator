"""v20a (2026-12-24) smoke test: the fixed scales (constant in time, per depth class), their numbers, the z round trip,
the climatology kept aside unchanged, and the geography inputs"""
import os, torch
os.environ.setdefault("SHARP", "0.00390625 0.00390625")
import full, fast; from full import nat
dev = torch.device("cuda")
grid, norm, step, ice, joint, losses, mask, area = full.build(dev); c = step.coupler
s1, s2 = torch.tensor([5000 * 16], device=dev), torch.tensor([5000 * 16 + 1000], device=dev)
m1, d1 = norm.state(s1); m2, d2 = norm.state(s2)
print("SMOKE fixed in time:", float((m1 - m2).abs().max()), float((d1 - d2).abs().max()))
cm1, _ = joint.clim.state(s1); cm2, _ = joint.clim.state(s2)
print("SMOKE climatology still varies (SST mean change over 1000 steps, max):", float((cm1[:, 2] - cm2[:, 2]).abs().max()))
cls = torch.bucketize(joint.ht.double(), torch.tensor(fast.DEPTH_CLASSES, dtype=torch.float64, device=dev))
names = "heat salt SST SSS u v".split()
for k, nm in enumerate(("shelf", "slope", "deep")):
    sel = cls == k; h = joint.ht[sel]
    row = []
    for v in range(6):
        mm, ss = m1[0, v, sel], d1[0, v, sel]
        if v < 2:
            mm, ss = mm / h, ss / h       # per metre of depth
            if v == 0: mm, ss = mm / (nat.CP0 * nat.RHO0), ss / (nat.CP0 * nat.RHO0)
            else: mm, ss = mm / nat.RHO0, ss / nat.RHO0
        row.append(f"{names[v]} {float(mm.mean()):.4g}+-{float(ss.mean()):.3g}")
    em, es = joint.eta_norm.stats(s1)
    print(f"SMOKE class {nm} ({int(sel.sum())} cells): " + "; ".join(row) + f"; eta {float(em[0, sel].mean()):.3g}+-{float(es[0, sel].mean()):.3g}")
data = full.Data(range(1980, 1981), grid, norm, dev)
d = torch.tensor([full.day_of("1980-04-01")])
l2 = data.true_start(d, c.to_grid).last2
x = c.physical(c.at_ocean(l2[:, 6:]).double(), torch.tensor([int(d) * 16 - 1], device=dev))
mm, ss = norm.state(torch.tensor([int(d) * 16 - 1], device=dev))
back = (x - mm) / ss
print("SMOKE z round trip, largest error:", float((back - c.at_ocean(l2[:, 6:]).double()).abs().max()))
print("SMOKE start z: rms by variable", [round(float(back[0, v].pow(2).mean().sqrt()), 3) for v in range(6)], "max |z|", [round(float(back[0, v].abs().max()), 2) for v in range(6)])
print("SMOKE geography (4, N): min", joint.geo.amin(1).tolist(), "max", joint.geo.amax(1).tolist())
print("SMOKE loss target z (CLIM) day 1980-04-01 rms:", [round(float(data.day_z(d)[0, v].pow(2).mean().sqrt()), 3) for v in range(6)])
