"""The free run's two failure sites (joint_bias_e3): each worst cell's physical value against the normalisation's
mean and std there, its wet neighbours, and the same for its neighbours' std (is it a tiny-std cell?)."""
import os, sys, numpy as np, torch
os.environ.setdefault("MODE", "eval")
sys.path.insert(0, "/scratch/pawsey0364/txs156/OM2-emulator/research/joint")
import full as F, train as T
from train import nat, npl
dev = torch.device("cpu")
grid, normalisation, coupler, *_ = npl.build(dev)
oc = np.asarray(grid.ocean_cells); H, W = grid.mask.shape
index = -np.ones(H * W, int); index[oc] = np.arange(len(oc))
names = ["heat", "salt", "SST", "SSS", "u", "v"]
for lab in ("test", "control"):
    d = torch.load(F.ROOT / "native" / os.environ.get("JOINT_RUN", "joint_bias") / f"diag_{lab}.pt", weights_only=False)
    r0, r1 = d[0], d[-2]
    first = F.day_of("2005-02-01") if lab == "test" else F.day_of("1990-05-01")
    for v in (0, 4, 5):
        c = int(torch.nan_to_num(r1["z"][v].float().abs(), nan=0).argmax())
        j, i = divmod(int(oc[c]), W)
        day = (first + r1["day"] - 1) if lab == "test" else (first + (r1["day"] - 1) % 365)
        steps = torch.tensor([day * nat.STEPS_PER_DAY + nat.STEPS_PER_DAY // 2])
        mean, std = normalisation.state(steps)
        mean, std = mean[0, v].double(), std[0, v].double()
        wet = grid.mask[max(j - 1, 0):j + 2, [(i - 1) % W, i, (i + 1) % W]].astype(int)
        nb = [index[jj * W + ii % W] for jj in range(j - 2, j + 3) for ii in range(i - 2, i + 3)
              if 0 <= jj < H and index[jj * W + ii % W] >= 0 and (jj, ii) != (j, i)]
        print(f"{lab} {names[v]} cell ({j},{i}) lat {grid.latitude[j]:.1f} lon {grid.longitude[i] % 360:.1f}; "
              f"wet 3x3:\n{wet}\n  day {r0['day']}: {float(r0['oc'][v, c]):.4g}  day {r1['day']}: {float(r1['oc'][v, c]):.4g}"
              f"  (z {float(r0['z'][v, c]):.0f} -> {float(r1['z'][v, c]):.0f}); clim mean {float(mean[c]):.4g} std {float(std[c]):.3g};"
              f" neighbours' std median {float(std[nb].median()):.3g} min {float(std[nb].min()):.3g}", flush=True)
