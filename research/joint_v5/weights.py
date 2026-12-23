import numpy as np, torch
torch.Tensor.pin_memory = lambda self, *a, **k: self
import full; from full import T, nat, npl, icep, fast
from pathlib import Path; npl.WEATHER_PATH = Path("/scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt")
grid, norm, step, ice, joint, losses, mask, area = full.build(torch.device("cpu")); J = grid.ocean_cells // 360; I = grid.ocean_cells % 360
print("ice vector inputs", sorted(icep.VECTOR_INPUTS), "flagged corner", fast.ICE_CORNER)
a = np.asarray(area.double()).reshape(300, 360); a = a / a[np.asarray(mask).reshape(300, 360) > 0].mean()
g = {"299": [299], "298": [298], "296-297": [296, 297], "290-295": range(290, 296), "280-289": range(280, 290), "260-279": range(260, 280), "100-200": range(100, 201), "0-39": range(40)}
sd = norm._state(torch.tensor([full.day_of("2004-05-01") * 16]))[1][0].double().numpy(); fs = norm.flux_scale.double().numpy(); fm = norm._flux(torch.tensor([full.day_of("2004-05-01") * 16]))[0].double().numpy()
for n, r in g.items():
    q = np.isin(J, list(r)); print(n, f"loss weight per cell (mean cell = 1) {a[J[q], I[q]].mean():.3f}; share of the loss {a[J[q], I[q]].sum() / a[J, I].sum():.4f}; std used to scale u, v {np.median(sd[4][q]):.3f} {np.median(sd[5][q]):.3f} m/s")
q = np.flatnonzero(J == 299); w = np.abs(fm[1][q] / fs[1]); k = q[np.argsort(-w)[:5]]; print("freshwater scale", fs[1], "top-row mean flux, largest:", [(int(I[x]), float(fm[1][x] / fs[1])) for x in k], "median", np.median(w))
tr = torch.load(T.ROOT / "native/train_2004.pt", weights_only=False, mmap=True)["rest"][:1600:100, 1].float().numpy(); m = np.abs(tr).max(0); print("freshwater input file, max |F| row 299:", np.sort(m[q])[-5:], "at i", I[q[np.argsort(m[q])[-5:]]], "row 298:", np.sort(m[J == 298])[-5:])
