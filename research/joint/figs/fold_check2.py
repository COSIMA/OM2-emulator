import numpy as np, torch
R = "/scratch/pawsey0364/txs156/OM2-emulator"
f = torch.load(f"{R}/native/joint_pilot_maps/free_test.pt", weights_only=False)
M = torch.stack([x.float() for _, x in f["monthly"]]).numpy()
cells = torch.load(f"{R}/ice/ice_year_1970.pt", weights_only=False, mmap=True)["cells"].numpy()
H, W = 300, 360
def to2d(x):
    g = np.full(H * W, np.nan); g[cells] = x; return g.reshape(H, W)
names = {0: "heat", 1: "salt", 2: "sst", 3: "sss", 4: "u", 5: "v"}
print("row: rms error / rms over rows 280-298, per field (annual mean)")
for c, n in names.items():
    e = to2d(M[:, c].mean(0) - M[:, 12 + c].mean(0))
    base = np.sqrt(np.nanmean(e[280:299] ** 2))
    print(f"{n:5s} " + " ".join(f"{j}:{np.sqrt(np.nanmean(e[j] ** 2)) / base:.2f}" for j in (290, 295, 297, 298, 299)))
for c, n in ((6, "ice area"), (7, "ice vol"), (8, "snow")):
    e = to2d(M[:, c].mean(0) - M[:, c + 3].mean(0))
    base = np.sqrt(np.nanmean(e[280:299] ** 2))
    print(f"{n:8s} " + " ".join(f"{j}:{np.sqrt(np.nanmean(e[j] ** 2)) / base:.2f}" for j in (290, 295, 297, 298, 299)))
