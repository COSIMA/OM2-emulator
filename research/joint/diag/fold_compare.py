"""Point-wise emulator vs ACCESS-OM2 / CICE at the tripole fold, month by month, from a free run's monthly maps
(full.py free_run: channels 0-5 emulator heat salt SST SSS u v; 6-8 emulator ice A V S; 9-11 CICE A V S;
12-17 ACCESS-OM2 heat salt SST SSS u v)."""
import sys, numpy as np, torch
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native_pool as npl, native as nat
run = sys.argv[1] if len(sys.argv) > 1 else "test_s1"
d = torch.load(f"/scratch/pawsey0364/txs156/OM2-emulator/native/joint_full/free_{run}.pt", weights_only=False)
grid = nat.Grid(npl.MONTHLY_PATH, npl.WEATHER_PATH, npl.RESTORE_TARGET_PATH)
H, W = grid.mask.shape
jj, ii = np.divmod(grid.ocean_cells, W)
lat = grid.latitude[jj]
fold = jj >= 297                                   # the fold's last three rows
arctic = (lat > 65) & ~fold                        # the rest of the Arctic, for scale
names = ["heat", "salt", "SST", "SSS", "u", "v"]
print(f"{run}: {len(d['monthly'])} months; fold rows j>=297: {fold.sum()} cells; other Arctic: {arctic.sum()} cells")
print("month    | fold RMS emu-ACCESS: " + " ".join(f"{n:>8}" for n in names) + " | Arctic RMS: " + " ".join(f"{n:>7}" for n in ("SST", "u", "v")) + " | ice V fold emu/CICE max  A fold emu/CICE mean")
for m, x in d["monthly"]:
    x = x.numpy().astype(np.float64)
    diff = x[0:6] - x[12:18]
    f = [np.sqrt(np.nanmean(diff[k, fold] ** 2)) for k in range(6)]
    a = [np.sqrt(np.nanmean(diff[k, arctic] ** 2)) for k in (2, 4, 5)]
    print(f"{m}  | {' '.join(f'{v:8.3g}' for v in f)} | {' '.join(f'{v:7.3g}' for v in a)} | "
          f"{x[7, fold].max():7.2f} / {x[10, fold].max():5.2f}   {x[6, fold].mean():.2f} / {x[9, fold].mean():.2f}")
# the worst fold cells in the first months: where it starts
print("\nlargest |u| error at the fold, by month (cell j,i: emulator vs ACCESS, m/s):")
for m, x in d["monthly"][:8]:
    x = x.numpy()
    e = np.abs(x[4, fold] - x[16, fold]); k = np.argsort(e)[-3:][::-1]
    cells = [(int(jj[fold][q]), int(ii[fold][q]), float(x[4, fold][q]), float(x[16, fold][q])) for q in k]
    print(m, " ".join(f"({a},{b}) {u:+.3f}/{t:+.3f}" for a, b, u, t in cells))
