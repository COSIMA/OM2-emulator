"""Which guard makes v20h's one-day ocean steps unfittable? (Spartan, 25 Dec 2026)
One-day windows from ACCESS-OM2's own states (fast.window, as training's validation runs them, 2 members, no gradient,
uncompiled), with one epoch's weights, in several seasons. Per case: the day-1 ocean loss (CRPS + wavelet, as the
training reports it), each ocean variable's error (area-weighted RMS of the members' mean minus the truth, in the
loss's z units), and the share of ocean cells each guard changed per step.
python guard_test.py WEIGHTS CASE   (CASE label only; the guards are set by the env: GUARD_A, GUARD_B, LAYER_IN_COLUMN,
GUARD_D, SST_SOURCE)"""
import os, sys, numpy as np, torch
import full, fast
from full import T, nat, npl
dev = torch.device("cuda"); torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
grid, norm, step, ice, joint, losses, mask, area = full.build(dev)
s = torch.load(sys.argv[1], map_location=dev, weights_only=False)
step.network.load_state_dict(s["network"]); ice.unet.load_state_dict(s["ice"])
joint.core = joint._core                       # uncompiled, so the guards can count
fast.GUARD_STATS = []
dates = ["1990-01-15", "1990-01-20", "1990-04-15", "1990-04-20", "1990-07-15", "1990-07-20", "1990-10-15", "1990-10-20"]
data = full.Data(range(1989, 1991), grid, norm, dev)
loader = T.JointLoader(data, npl.GridTables(grid, dev), dev)
names = "heat salt SST SSS u v eta".split()
rec = []
field0 = losses[0]
def field(**k):          # the training's CRPS, plus each variable's error of the members' mean
    if k["pred_t"].shape[1] != 7: return field0(**k)      # the ice's call
    p, t, a = k["pred_t"].float(), k["target_t"].float(), k["area"].float()
    B = p.shape[0] // k["n_members"]
    pm = p.view(B, k["n_members"], *p.shape[1:]).mean(1); tm = t.view(B, k["n_members"], *t.shape[1:])[:, 0]
    m = k["mask"]; w = a * (m.float().view(a.shape) if m is not None and m.numel() == a.numel() else 1.0)
    w = w / w.sum()
    e = (((pm - tm) ** 2).nan_to_num(1e6) * w).sum((-2, -1)).mean(0).sqrt()
    rec.append(e.cpu())
    return field0(**k)
losses = (field, losses[1])
out = []
with torch.no_grad():
    for d_ in dates:
        d = torch.tensor([full.day_of(d_)]).repeat_interleave(T.MEMBERS)
        _, every = fast.window(joint, data, loader, d, 1, set(), losses, mask, area, dev, T.MEMBERS)
        out.append(float(every[0, 0]))
E = torch.stack(rec).mean(0)
G = {k: np.mean([g[k] for g in fast.GUARD_STATS if k in g]) for k in fast.GUARD_STATS[0]} if fast.GUARD_STATS else {}
print(f"GUARD {sys.argv[2]}: ocean day-1 loss {np.mean(out):.3f} (by date {' '.join(f'{x:.2f}' for x in out)}) | error " +
      " ".join(f"{n} {float(v):.3f}" for n, v in zip(names, E)) + " | cells changed per step " +
      " ".join(f"{k} {100 * v:.2f}%" for k, v in G.items()), flush=True)
