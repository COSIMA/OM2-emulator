"""The dissipation sweep's free runs (8 strengths x 8 members, 1981) against ACCESS-OM2 1981: when each strength goes
astray, the zonal-wavenumber spectra of the monthly maps (energy ratio to ACCESS-OM2 by scale), the ensemble spread
(intrinsic variability) by month, and the rms error of the ensemble mean. Only months before any member went astray."""
import os, sys, glob, torch, numpy as np, xarray as xr
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
from Experiment import native_pool as pool
from Emulator.om2_loss_functions import grid_row_length_km, zonal_wavenumber_bands
R = "/scratch/pawsey0364/txs156/OM2-emulator/native/freerun/"
grid = nat.Grid(pool.MONTHLY_PATH, pool.WEATHER_PATH, pool.RESTORE_TARGET_PATH)
H, W = grid.mask.shape
cells = np.asarray(grid.ocean_cells); area = grid.area / grid.area.sum()
with xr.open_dataset(pool.GRID_PATH) as g:
    rows = grid_row_length_km(g["geolat_t"].values, g["geolon_t"].values)
band, weight, k_band = zonal_wavenumber_bands(rows, W)
nb = band.max() + 1
wl = 1 / k_band                                                           # wavelength, km
groups = {">2000 km": wl > 2000, "500-2000 km": (wl <= 2000) & (wl > 500), "<500 km": wl <= 500}
V, NAMES = [2, 3, 4, 5], ["SST", "SSS", "u", "v"]

def spectrum(x):
    """(..., N) ocean values -> (..., bands) zonal band energy (land 0, ocean mean removed)."""
    full = np.zeros(x.shape[:-1] + (H * W,)); full[..., cells] = x - (x * area).sum(-1, keepdims=True)
    p = np.abs(np.fft.rfft(full.reshape(x.shape[:-1] + (H, W)), axis=-1)[..., 1:]) ** 2 * weight
    return np.stack([p.reshape(x.shape[:-1] + (-1,))[..., band == b].sum(-1) for b in range(nb)], -1)

acc = torch.load(R + "accessom2_1981_2005/accessom2.pt", weights_only=False)["monthly"][:12].numpy()   # (12, 8, N)
runs = {}
for f in sorted(glob.glob(R + os.environ.get("TEST", "test2_u01200_1981") + "/member_*.pt")):
    m = torch.load(f, weights_only=False)
    runs.setdefault(m["dissipation"], []).append(m)
acc_spec = spectrum(acc[:, V])                                            # (12, 4, bands)
ref_spread = None
for kappa in sorted(runs):
    ms = runs[kappa]
    first_day = ms[0]["first_day"]
    astray = [x["astray_day"] - first_day for x in ms if x["astray_day"] >= 0]
    X = np.stack([x["monthly"].numpy() for x in ms])[:, :, V]             # (members, months, 4, N)
    month_end = np.cumsum([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
    good = int((month_end <= min(astray)).sum()) if astray else 12        # whole months before any member went astray
    print(f"\n=== kappa {kappa:.2e} per step: astray {len(astray)}/{len(ms)} (day of year {min(astray) if astray else '-'}"
          f"-{max(astray) if astray else '-'}); {good} clean months", flush=True)
    if good == 0:
        continue
    X = X[:, :good]
    spec = spectrum(X).mean(0)                                            # (good, 4, bands)
    for gname, sel in groups.items():
        r = spec[..., sel].sum(-1) / acc_spec[:good, :, sel].sum(-1)      # (good, 4)
        print(f"  spectrum / ACCESS-OM2, {gname:12s} (last clean month; mean of clean months): "
              + "  ".join(f"{n} {r[-1, i]:.2f} ({r[:, i].mean():.2f})" for i, n in enumerate(NAMES)))
    spread = np.sqrt((X.var(0, ddof=1) * area).sum(-1))                   # (good, 4) area-mean member std
    err = np.sqrt((((X.mean(0) - acc[:good, V]) ** 2) * area).sum(-1))
    for mo in range(good):
        print(f"  month {mo + 1:2d}: spread " + " ".join(f"{spread[mo, i]:.3g}" for i in range(4))
              + " | rms error " + " ".join(f"{err[mo, i]:.3g}" for i in range(4)))
print("\n(columns SST degC, SSS psu, u m/s, v m/s)")
