"""bgrid.project leaves ACCESS-OM2's tracer-cell velocities unchanged (they are M U by construction), and how many
CGLS iterations that takes; what it does to a random field and to a one-corner cell."""
import sys, time, numpy as np, torch, netCDF4
sys.path.insert(0, "/scratch/pawsey0364/txs156/OM2-emulator/research/joint")
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
import bgrid
from Experiment import native as nat
ocean = np.load(sys.argv[1]) if len(sys.argv) > 1 else None
with netCDF4.Dataset(bgrid.SNAP) as d:
    d.set_auto_mask(False)
    raw = {k: np.asarray(d[k][100:103], dtype=np.float32) for k in ("usurf", "vsurf")}
for k in raw:
    raw[k][np.abs(raw[k]) > 1e19] = np.nan
H, W = raw["usurf"].shape[1:]
T_full = {k: nat.u_to_t(raw[k]) for k in raw}                          # the ingest's tracer-cell velocities
mask = np.load("/tmp/claude_tmask.npy") if ocean is None else ocean
oc = np.flatnonzero(mask.ravel())
op = bgrid.build(oc, (H, W))
print("tracer cells by wet corners:", {k: int((op["count"] == k).sum()) for k in range(5)}, "corners:", len(op["u_idx"]))
dev = torch.device("cpu")
o = tuple(op[k].to(dev) for k in ("t_idx", "t_w", "u_idx", "u_w"))
T = torch.from_numpy(np.stack([np.nan_to_num(T_full[k].reshape(3, -1)[:, oc]) for k in raw], 1)).double()   # (3, 2, N)
for iters in (10, 20, 30, 50, 100):
    t0 = time.time(); P = bgrid.project(T, o, iters); dt = time.time() - t0
    err = (P - T).abs()
    print(f"iters {iters}: truth max |P(T) - T| {float(err.max()):.2e} m/s, rms {float(err.pow(2).mean().sqrt()):.2e} "
          f"(truth rms {float(T.pow(2).mean().sqrt()):.3f}); {dt:.2f} s on CPU")
one = torch.nonzero(op["count"] == 1)[:5, 0]
X = T.clone(); X[..., one] += 1.0
P = bgrid.project(X, o, 50)
print("kick +1 m/s at five one-corner cells: kept", [f"{float(v):.2f}" for v in (P - T)[0, 0, one]])
