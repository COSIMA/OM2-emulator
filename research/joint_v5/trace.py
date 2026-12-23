"""monthly history of suspect cells in a free run, against ACCESS-OM2's own: python trace.py RUN LABEL j,i ..."""
import sys, numpy as np, torch
R = "/scratch/pawsey0364/txs156/OM2-emulator/"; run, lab = sys.argv[1:3]
tm = np.load(R + "research/joint_v5/vbound/tmask.npy").astype(bool); c = np.flatnonzero(tm.ravel()); inv = {int(x): k for k, x in enumerate(c)}
D = torch.load(R + f"native/{run}/free_{lab}.pt", weights_only=False); M = D["monthly"]
print("monthly entry:", [(type(x).__name__, tuple(getattr(x, "shape", ()))) for x in (M[0].values() if isinstance(M[0], dict) else M[0])], list(M[0]) if isinstance(M[0], dict) else "")
for a in sys.argv[3:]:
    j, i = map(int, a.split(",")); k = inv[j * 360 + i]; print("cell", a)
    for m in M:
        it = list(m.items()) if isinstance(m, dict) else list(enumerate(m)); line = []
        for n, x in it:
            if hasattr(x, "shape") and x.shape and x.shape[-1] == len(c): line.append(f"{n}: " + " ".join(f"{float(v):.3g}" for v in np.asarray(x).reshape(-1, len(c))[:, k]))
            elif not hasattr(x, "shape") or not x.shape: line.append(f"{n}={x}")
        print("  ", " | ".join(line))
