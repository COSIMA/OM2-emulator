"""MOM's tau (u_to_t'd, as our ingest) against the merge built CICE's way, January 1970 (MOM step k+1 vs CICE step k):
  ice part   -aice_T * u2t(strocn / aiu)        (CICE: strocnxT = strocnx / aiu, u2t; cpl: - strocnxT * aice)
             vs. the current  -aice_T * u_to_t(strocn)
  open water (1 - aice) * bulk, the bulk on winds rotated to the grid (ANGLET) or not
all through MOM's t->u->t (stress_test.py), by region."""
import numpy as np, netCDF4 as nc, torch
exec(open("stress_test.py").read().split("a = ice[\"area\"].double()\nfor k in")[0])
f = f"{R}/rerun_step/output000/ice/OUTPUT/iceh_inst.1970-01.nc"
ds = nc.Dataset(f); ds.set_auto_mask(False)
gk = lambda n: np.where(np.abs(ds[n][K]) > 1e19, np.nan, ds[n][K]).astype(np.float64)
ta = np.asarray(ds["tarea"][:], dtype=np.float64)
ai = np.nan_to_num(gk("aice_1"))
north = lambda x: np.concatenate([x[..., 1:, :], x[..., -1:, :]], -2)
east = lambda x: np.roll(x, -1, -1)
w = [ta, east(ta), north(ta), north(east(ta))]
aiu = sum(wi * x for wi, x in zip(w, [ai, east(ai), north(ai), north(east(ai))])) / sum(w)
at_cells = lambda x: torch.from_numpy(np.nan_to_num(x).reshape(len(K), -1)[:, cells])
with np.errstate(invalid="ignore", divide="ignore"):
    per_ice = {c: np.where(aiu > 1e-6, gk(f"strocn{c}_1") / aiu, 0.0) for c in "xy"}
ice_new = {c: -aice * at_cells(u_to_t(per_ice[c])) for c in "xy"}
ice_old = {c: -aice * i("to_ocean", f"strocn{c}_1") for c in "xy"}
# winds rotated to the grid: CICE's uatm = uas cos(ANGLET) + vas sin(ANGLET), vatm = vas cos - uas sin
ang = torch.from_numpy(np.asarray(ds["ANGLET"][:], dtype=np.float64).ravel()[cells])
uas_g = uas * torch.cos(ang) + vas * torch.sin(ang)
vas_g = vas * torch.cos(ang) - uas * torch.sin(ang)
bulk_rot = open_ocean_fluxes(tas[:, None], huss[:, None], uas_g[:, None], vas_g[:, None], psl[:, None],
                             (sst + 273.15)[:, None], uo[:, None], vo[:, None])[:, :, 0]
a = ice["area"].double()
regions = {"all": torch.ones_like(lat, dtype=bool), "tropics": lat.abs() < 20, "N of 65": lat > 65,
           "S of -55": lat < -55, "ice > 0.5": (aice > 0.5).all(0)}
for c, k, col in (("x", "taux", 2), ("y", "tauy", 3)):
    variants = {"current": smooth(ow * bulk[:, col] + ice_old[c]),
                "ice CICE-way": smooth(ow * bulk[:, col] + ice_new[c]),
                "+ rotated wind": smooth(ow * bulk_rot[:, col] + ice_new[c])}
    for reg, sel in regions.items():
        m = mom[k][:, sel]
        rms = lambda x: (x.pow(2) * a[sel]).sum(1).div(a[sel].sum()).mean().sqrt().item()
        print(f"{k} {reg:9s} rms MOM {rms(m):.4g}: " + ", ".join(f"{n} {rms(m - p[:, sel]) / rms(m):.1%}" for n, p in variants.items()), flush=True)
print("ANGLET range", float(ang.min()), float(ang.max()))
