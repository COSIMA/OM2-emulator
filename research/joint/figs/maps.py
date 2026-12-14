"""Evaluation maps from a joint free run (full.py free_run's RUN/free_test.pt): each case = the emulator's mean |
the reference's mean (same colour scale) | emulator - reference.
  ice (vs CICE): area fraction, volume (m), snow volume (m), each summed over the 5 categories; Arctic and Antarctic;
       winter and summer (JFM / JAS, by hemisphere): 3 x 2 x 2 pairs = 24 panels
  ocean (vs ACCESS-OM2/MOM5): column heat, column salt, SST, SSS, speed of the monthly-mean surface current; the
       run's mean: 5 pairs = 10 panels
Trends (and the control vs RYF9091) need the multi-year runs; this is the 1-year pilot test.
usage: python maps.py RUN_DIR OUT_PREFIX"""
import sys
import numpy as np, torch, netCDF4 as nc, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
R = "/scratch/pawsey0364/txs156/OM2-emulator"
run, prefix = sys.argv[1], sys.argv[2]
f = torch.load(f"{run}/free_test.pt", weights_only=False)
months = [m for m, _ in f["monthly"]]
M = torch.stack([x.float() for _, x in f["monthly"]]).numpy()            # (months, C, N)
print("months", months[0], "..", months[-1], "channels", M.shape[1])
cells = torch.load(f"{R}/ice/ice_year_1970.pt", weights_only=False, mmap=True)["cells"].numpy()
assert len(cells) == M.shape[2], (len(cells), M.shape)
H, W = 300, 360
with nc.Dataset(f"{R}/rerun_step/output000/ice/OUTPUT/iceh_inst.1970-01.nc") as d:
    tlat, tlon = (np.asarray(d[v][:], float) for v in ("TLAT", "TLON"))
    assert np.isfinite(tlat).all() and np.abs(tlat).max() <= 90
with nc.Dataset(f"{R}/data/ryf9091_ocean/ocean_grid.nc") as d:
    glon, glat = np.asarray(d["geolon_t"][:], float), np.asarray(d["geolat_t"][:], float)
def to2d(x):
    g = np.full(H * W, np.nan); g[cells] = x; return g.reshape(H, W)
mon = np.array([int(m[5:7]) for m in months])
JFM, JAS = np.isin(mon, [1, 2, 3]), np.isin(mon, [7, 8, 9])
EMU_OCEAN, EMU_ICE, CICE, ACCESS = slice(0, 6), slice(6, 9), slice(9, 12), slice(12, 18)
plt.rcParams.update({"font.size": 8})

def polar(ax, x, south, **kw):
    lat = -tlat if south else tlat
    r = 2 * np.tan(np.deg2rad(90 - lat) / 2)
    xx, yy = r * np.sin(np.deg2rad(tlon)), (1 if south else -1) * r * np.cos(np.deg2rad(tlon))
    rows = np.where((lat > 40).any(1))[0]                 # the hemisphere's rows; coordinates stay finite
    z = np.where(lat > 45, x, np.nan)[rows]
    m = ax.pcolormesh(xx[rows], yy[rows], np.ma.masked_invalid(z), shading="nearest", **kw)
    lim = 2 * np.tan(np.deg2rad(40) / 2)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_facecolor("#d9d9d9")
    return m

def sym(x, q=99):
    v = np.nanpercentile(np.abs(x), q); return v if v > 0 else 1.0

# ---- ice: 24 panels
names = [("area fraction", 0, "Blues", (0, 1)), ("ice volume (m)", 1, "Blues", None), ("snow volume (m)", 2, "Blues", None)]
fig, axes = plt.subplots(6, 6, figsize=(16, 15), constrained_layout=True)
row = 0
for vname, c, cmap, rng in names:
    for south, hemi in ((False, "Arctic"), (True, "Antarctic")):
        for col, (season, sel) in enumerate(((("winter", JAS if south else JFM)), ("summer", JFM if south else JAS))):
            ref = to2d(M[sel, CICE][:, c].mean(0)); emu = to2d(M[sel, EMU_ICE][:, c].mean(0)); err = emu - ref
            a, r, b = axes[row, 3 * col], axes[row, 3 * col + 1], axes[row, 3 * col + 2]
            hem = (tlat > 0) if not south else (tlat < 0)
            top = rng[1] if rng else np.nanpercentile(np.where(hem, np.fmax(emu, ref), np.nan), 99.5) or 1
            m1 = polar(a, emu, south, cmap=cmap, vmin=0, vmax=top)
            m0 = polar(r, ref, south, cmap=cmap, vmin=0, vmax=top)
            v = sym(np.where(hem, err, np.nan))
            m2 = polar(b, err, south, cmap="RdBu_r", norm=TwoSlopeNorm(0, -v, v))
            a.set_title(f"{hemi} {season} {vname}: emulator"); r.set_title("CICE"); b.set_title("emulator − CICE")
            fig.colorbar(m0, ax=[a, r], shrink=0.8); fig.colorbar(m2, ax=b, shrink=0.8)
        row += 1
fig.suptitle(f"Sea ice, {months[0]}–{months[-1]}: emulator | CICE | emulator − CICE (winter/summer = JFM/JAS by hemisphere)", fontsize=11)
fig.savefig(f"{prefix}_ice.png", dpi=130); plt.close(fig)

# ---- ocean: 10 panels
emu, ref = M[:, EMU_OCEAN], M[:, ACCESS]
def fields(x):
    return {"column heat (GJ/m²)": x[:, 0].mean(0) / 1e9, "column salt (kg/m²)": x[:, 1].mean(0),
            "SST (°C)": x[:, 2].mean(0), "SSS (psu)": x[:, 3].mean(0),
            "surface speed (m/s)": np.sqrt(x[:, 4] ** 2 + x[:, 5] ** 2).mean(0)}
fe, fr = fields(emu), fields(ref)
fig, axes = plt.subplots(5, 3, figsize=(17, 16), constrained_layout=True)
lon = np.where(glon < -280, glon + 360, glon)
for i, k in enumerate(fe):
    u2, r2, e2 = to2d(fe[k]), to2d(fr[k]), to2d(fe[k] - fr[k])
    lo, hi = np.nanpercentile(r2, [1, 99])
    m1 = axes[i, 0].pcolormesh(lon, glat, np.ma.masked_invalid(u2), shading="nearest", cmap="viridis", vmin=lo, vmax=hi)
    m0 = axes[i, 1].pcolormesh(lon, glat, np.ma.masked_invalid(r2), shading="nearest", cmap="viridis", vmin=lo, vmax=hi)
    v = sym(e2)
    m2 = axes[i, 2].pcolormesh(lon, glat, np.ma.masked_invalid(e2), shading="nearest", cmap="RdBu_r", norm=TwoSlopeNorm(0, -v, v))
    axes[i, 0].set_title(f"{k}: emulator"); axes[i, 1].set_title("MOM5 (ACCESS-OM2)")
    axes[i, 2].set_title(f"emulator − MOM5 (rms {np.sqrt(np.nanmean(e2 ** 2)):.3g})")
    for a, m in ((axes[i, 0], m1), (axes[i, 1], m0), (axes[i, 2], m2)):
        a.set_facecolor("#d9d9d9"); a.set_xlim(-280, 80); a.set_ylim(-80, 90); fig.colorbar(m, ax=a, shrink=0.85)
fig.suptitle(f"Ocean, mean {months[0]}–{months[-1]}: emulator | MOM5 | emulator − MOM5", fontsize=11)
fig.savefig(f"{prefix}_ocean.png", dpi=130); plt.close(fig)
print("written", prefix)
