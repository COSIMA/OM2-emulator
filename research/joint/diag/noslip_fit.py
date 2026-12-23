"""How much faster ACCESS-OM2's surface velocity decays at tracer cells with land corners: per class of wet corners
(1-4), the step-to-step persistence |rho| of the complex velocity w = u + iv (rotation removed):
rho = sum w(t+1) conj w(t) / sum |w(t)|^2, pooled over the class's cells and every step of a month; and per cell for the
1-2 corner classes. The no-slip damping per step for class k: 1 - |rho_k| / |rho_4| (the interior's decay is the
network's own to learn)."""
import sys, numpy as np, netCDF4, torch
sys.path.insert(0, "/scratch/pawsey0364/txs156/OM2-emulator/research/joint")
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
import bgrid
from Experiment import native as nat
mask = np.load("/tmp/claude_tmask.npy"); oc = np.flatnonzero(mask.ravel())
op = bgrid.build(oc, mask.shape); count = op["count"].numpy()
out = {}
for year, month in ((1970, 1), (1970, 7), (1985, 1), (1985, 7)):
    f = bgrid.ROOT / "rerun" / str(year) / "ocean" / f"ocean_step_snap__{year}_{month:02d}.nc"
    with netCDF4.Dataset(f) as d:
        d.set_auto_mask(False)
        u, v = (np.asarray(d[k][:], dtype=np.float32) for k in ("usurf", "vsurf"))
    for x in (u, v):
        x[np.abs(x) > 1e19] = np.nan
    w = (np.nan_to_num(nat.u_to_t(u)) + 1j * np.nan_to_num(nat.u_to_t(v))).reshape(len(u), -1)[:, oc]
    a, b = w[:-1], w[1:]
    row = {}
    for k in (1, 2, 3, 4):
        s = count == k
        rho = (b[:, s] * a[:, s].conj()).sum() / (np.abs(a[:, s]) ** 2).sum()
        row[k] = abs(rho)
    cell = np.abs((b * a.conj()).sum(0) / np.maximum((np.abs(a) ** 2).sum(0), 1e-30))
    print(f"{year}-{month:02d}: |rho| per step " + " ".join(f"{k} corners {row[k]:.4f}" for k in row)
          + " | per cell, 1 corner: median %.4f p10 %.4f; 2 corners: median %.4f p10 %.4f" % (
              np.median(cell[count == 1]), np.percentile(cell[count == 1], 10),
              np.median(cell[count == 2]), np.percentile(cell[count == 2], 10)), flush=True)
    out[(year, month)] = row
rho = {k: np.mean([r[k] for r in out.values()]) for k in (1, 2, 3, 4)}
damp = {k: 1 - rho[k] / rho[4] for k in (1, 2, 3)}
print("mean |rho|:", {k: round(float(v), 4) for k, v in rho.items()})
print("no-slip damping per step:", {k: round(float(v), 5) for k, v in damp.items()},
      "e-folding:", {k: f"{nat.STEP_SECONDS / 3600 / max(v, 1e-9):.0f} h" for k, v in damp.items()})
