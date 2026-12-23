"""3. Sea-surface tilt force on the ice vs the air and ocean stresses: Arctic (lat > 65), aice > 0.5, Jan 1970 days 30-32.
tilt = g m |grad eta| per cell area, m = rhoi vice + rhos vsno (grid means); stresses CICE's (x aiu), all on t-cells."""
import sys, numpy as np, torch
from common import open_seg, reader
sys.path.insert(0, "/scratch/pawsey0364/txs156/OM2-emulator/research/ice")
from ingest import u_to_t
K0, K1 = 30 * 16, 32 * 16
d = open_seg(0); g = reader(d, K0, K1)
yr = torch.load("/scratch/pawsey0364/txs156/OM2-emulator/ice/ice_year_1970.pt", weights_only=False, mmap=True)
cells = yr["cells"].numpy()
at = lambda x: x.reshape(len(x), -1)[:, cells]
slope = yr["slope"][K0:K1].double().numpy()                       # (n, 2, N) d eta / dx, dy at the t-cells
st = yr["state"][K0:K1].double().numpy()
m = 917.0 * st[:, 5:10].sum(1) + 330.0 * st[:, 10:15].sum(1)
tilt = 9.80616 * m * np.hypot(slope[:, 0], slope[:, 1])
mag = lambda a, b: np.hypot(at(u_to_t(np.nan_to_num(g(a)))), at(u_to_t(np.nan_to_num(g(b)))))
air, ocn = mag("strairx_1", "strairy_1"), mag("strocnx_1", "strocny_1")
lat = np.asarray(d["TLAT"][:]).ravel()[cells]
sel = (lat > 65)[None] & (st[:, 0:5].sum(1) > 0.5) & (air > 0)
for name, ref in (("air", air), ("ocean", ocn)):
    r = tilt[sel] / np.maximum(ref[sel], 1e-12)
    print(f"tilt / |{name} stress|: median {np.median(r):.3f}, p90 {np.percentile(r, 90):.3f}  (|{name}| median {np.median(ref[sel]):.3g} N/m2)")
print(f"tilt force median {np.median(tilt[sel]):.3g} N/m2, p90 {np.percentile(tilt[sel], 90):.3g}; n {sel.sum()}")
