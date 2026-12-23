"""Does CICE's merge (cpl_forcing_handler.F90 get_i2o_fluxes) rebuild what MOM received, step by step?
MOM's flux at step k+1 vs CICE's parts at step k (January 1970, days 10-25):
  heat   = (1 - aice) (bulk(SST) + rlds + rsds (1 - alb)) + fhocn_ai + fswthru_ai,  alb = 0.069 - 0.011 cos(2 lat)
  stress = (1 - aice) tau_bulk - aice strocn
  salt   = fsalt_ai"""
import sys
import numpy as np, netCDF4 as nc, torch
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
sys.path.insert(0, "/scratch/pawsey0364/txs156/OM2-emulator/research/ice")
from Experiment.coupler import open_ocean_fluxes
from ingest import u_to_t
R = "/scratch/pawsey0364/txs156/OM2-emulator"
ice = torch.load(f"{R}/ice/ice_year_1970.pt", weights_only=False, mmap=True)
atm = torch.load(f"{R}/ice/atm_1970.pt", weights_only=False, mmap=True)["records"]
cells = ice["cells"].numpy()
K = np.arange(160, 400)
names = ice["names"]
i = lambda grp, n: ice[grp][K][:, names[grp].index(n)].double()
aice = ice["state"][K][:, 0:5].double().sum(1)
fo = ice["from_ocean"][K].double()
sst, uo, vo = fo[:, 0], fo[:, 2], fo[:, 3]
rec = atm[torch.as_tensor(K) // 2].double()
tas, huss, uas, vas, psl = rec[:, 0] + 273.15, rec[:, 1] / 1000, rec[:, 2], rec[:, 3], rec[:, 4] / 0.01 + 101325
rsds, rlds = rec[:, 5], rec[:, 6]
bulk = open_ocean_fluxes(tas[:, None], huss[:, None], uas[:, None], vas[:, None], psl[:, None],
                         (sst + 273.15)[:, None], uo[:, None], vo[:, None])[:, :, 0]     # (T, 4, N)
with nc.Dataset(f"{R}/rerun_step/output000/ocean/ocean_step_flux__1970_01.nc") as ds:
    ds.set_auto_mask(False)
    get = lambda v, uv=False: torch.from_numpy(np.nan_to_num((u_to_t if uv else (lambda x: x))(
        np.where(np.abs(ds[v][K[0] + 1:K[-1] + 2]) > 1e19, np.nan, ds[v][K[0] + 1:K[-1] + 2]).astype(np.float64))
        .reshape(len(K), -1)[:, cells]))
    mom = {"heat": get("sfc_hflux_coupler"), "taux": get("tau_x", True), "tauy": get("tau_y", True),
           "salt": get("sfc_salt_flux_ice"), "aice": get("aice")}
lat = torch.from_numpy(np.asarray(nc.Dataset(f"{R}/rerun_step/output000/ice/OUTPUT/iceh_inst.1970-01.nc")["TLAT"][:]).ravel()[cells]).double()
alb = 0.069 - 0.011 * torch.cos(2 * torch.deg2rad(lat))
ow = 1 - aice
parts = {"heat": ow * (bulk[:, 0] + rlds + rsds * (1 - alb)) + i("to_ocean", "fhocn_ai_1") + i("to_ocean", "fswthru_ai_1"),
         "taux": ow * bulk[:, 2] - aice * i("to_ocean", "strocnx_1"),
         "tauy": ow * bulk[:, 3] - aice * i("to_ocean", "strocny_1"),
         "salt": i("to_ocean", "fsalt_ai_1"), "aice": aice}
a = ice["area"].double()
for reg, sel in (("global", torch.ones_like(lat, dtype=bool)), ("ice zone |lat|>55", lat.abs() > 55), ("tropics", lat.abs() < 20)):
    for k in parts:
        m, p = mom[k][:, sel], parts[k][:, sel]
        rms = lambda x: (x.pow(2) * a[sel]).sum(1).div(a[sel].sum()).mean().sqrt().item()
        print(f"{reg:18s} {k:5s}: rms MOM {rms(m):.4g}, rms(MOM - parts) {rms(m - p):.4g} ({rms(m - p) / max(rms(m), 1e-30):.2e}), "
              f"global-mean diff {((m - p) * a[sel]).sum(1).div(a[sel].sum()).mean().item():.3g}", flush=True)
