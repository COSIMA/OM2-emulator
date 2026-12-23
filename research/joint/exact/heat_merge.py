"""Items 4, 5 (2026-12-16): the source of the heat merge residual (MOM's sfc_hflux_coupler - CICE's merge as
coupling/merge.py rebuilds it) and the heat of the freshwater flux (sfc_hflux_pme), January 1970 days 10-25."""
import sys
import numpy as np, netCDF4 as nc, torch
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
sys.path.insert(0, "/scratch/pawsey0364/txs156/OM2-emulator/research/ice")
from Experiment.coupler import open_ocean_fluxes
from ingest import u_to_t
R = "/scratch/pawsey0364/txs156/OM2-emulator"
MONTH = sys.argv[1] if len(sys.argv) > 1 else "01"
ice = torch.load(f"{R}/ice/ice_year_1970.pt", weights_only=False, mmap=True)
atm = torch.load(f"{R}/ice/atm_1970.pt", weights_only=False, mmap=True)["records"]
cells = ice["cells"].numpy()
m0 = {"01": 0, "07": 181}[MONTH] * 16                  # first CICE step of the month (1970 not leap)
K = m0 + np.arange(160, 400)
names = ice["names"]
i = lambda grp, n: ice[grp][K][:, names[grp].index(n)].double()
aice = ice["state"][K][:, 0:5].double().sum(1)
fo = ice["from_ocean"][K].double()
sst, uo, vo = fo[:, 0], fo[:, 2], fo[:, 3]
rec = atm[torch.as_tensor(K) // 2].double()
tas, huss, uas, vas, psl = rec[:, 0] + 273.15, rec[:, 1] / 1000, rec[:, 2], rec[:, 3], rec[:, 4] / 0.01 + 101325
rsds, rlds, prra, prsn = rec[:, 5], rec[:, 6], rec[:, 7] / 86400, rec[:, 8] / 86400
bulk = open_ocean_fluxes(tas[:, None], huss[:, None], uas[:, None], vas[:, None], psl[:, None],
                         (sst + 273.15)[:, None], uo[:, None], vo[:, None])[:, :, 0]
import glob
with nc.Dataset(glob.glob(f"{R}/rerun_step/output*/ocean/ocean_step_flux__1970_{MONTH}.nc")[0]) as ds:
    ds.set_auto_mask(False)
    k0 = K - m0
    get = lambda v: torch.from_numpy(np.nan_to_num(np.where(np.abs(ds[v][k0[0] + 1:k0[-1] + 2]) > 1e19, np.nan,
                                     ds[v][k0[0] + 1:k0[-1] + 2]).astype(np.float64)).reshape(len(K), -1)[:, cells])
    mom = {v: get(v) for v in ["sfc_hflux_coupler", "fprec", "fprec_melt_heat", "sfc_hflux_pme", "pme_net", "lprec",
                               "evap", "melt", "evap_heat", "sens_heat", "lw_heat", "swflx", "sfc_hflux_from_water_prec",
                               "sfc_hflux_from_water_evap", "runoff"]}
lat = torch.from_numpy(np.asarray(nc.Dataset(f"{R}/rerun_step/output000/ice/OUTPUT/iceh_inst.1970-01.nc")["TLAT"][:]).ravel()[cells]).double()
alb = 0.069 - 0.011 * torch.cos(2 * torch.deg2rad(lat))
ow = 1 - aice
fh, fsw, fresh = i("to_ocean", "fhocn_ai_1"), i("to_ocean", "fswthru_ai_1"), i("to_ocean", "fresh_ai_1")
parts = ow * (bulk[:, 0] + rlds + rsds * (1 - alb)) + fh + fsw
r = mom["sfc_hflux_coupler"] - parts
a = ice["area"].double()
LF, CP = 3.337e5, 3992.10322329649
cand = {
    "fprec_melt_heat (MOM)": mom["fprec_melt_heat"],
    "-Lf (1-a) prsn": -LF * ow * prsn,
    "-Lf prsn": -LF * prsn,
    "-Lf fprec (MOM)": -LF * mom["fprec"],
}
def rms(x, sel):
    return (x.pow(2) * a[sel]).sum(1).div(a[sel].sum()).mean().sqrt().item()
def mean(x, sel):
    return (x * a[sel]).sum(1).div(a[sel].sum()).mean().item()
for reg, sel in (("global", torch.ones_like(lat, dtype=bool)), ("|lat|>55", lat.abs() > 55)):
    print(f"== {MONTH} {reg}: residual rms {rms(r[:, sel], sel):.4g} mean {mean(r[:, sel], sel):.4g} (coupler rms {rms(mom['sfc_hflux_coupler'][:, sel], sel):.4g})", flush=True)
    for n, c in cand.items():
        c = c[:, sel]; rr = r[:, sel]
        s = (rr * c * a[sel]).sum() / (c * c * a[sel]).sum().clamp_min(1e-30)
        print(f"   {n:24s} rms {rms(c, sel):.4g} mean {mean(c, sel):.4g}; residual - it: rms {rms(rr - c, sel):.4g} "
              f"mean {mean(rr - c, sel):.4g}; best scale {s.item():.4f} -> rms {rms(rr - s * c, sel):.4g}", flush=True)
    # MOM's components: is coupler = swflx + lw + sens + evap_heat + fprec_melt_heat ?
    comp = mom["swflx"] + mom["lw_heat"] + mom["sens_heat"] + mom["evap_heat"] + mom["fprec_melt_heat"]
    print(f"   coupler - (sw+lw+sens+evap_heat+fprec_melt_heat): rms {rms((mom['sfc_hflux_coupler'] - comp)[:, sel], sel):.4g}", flush=True)
    # item 5: the heat of the freshwater flux
    pme = mom["sfc_hflux_pme"][:, sel]
    print(f"   sfc_hflux_pme rms {rms(pme, sel):.4g} mean {mean(pme, sel):.4g}", flush=True)
    sstk = sst[:, sel]                                       # MOM's SST at the end of step k (CICE's record k+1 would be k+1's)
    for n, f in (("cp pme_net SST", CP * mom["pme_net"][:, sel] * sstk),
                 ("cp (pme_net - runoff) SST", CP * (mom["pme_net"] - mom["runoff"])[:, sel] * sstk),
                 ("from_water_prec + from_water_evap", (mom["sfc_hflux_from_water_prec"] + mom["sfc_hflux_from_water_evap"])[:, sel]),
                 ("cp (lprec+fprec+melt-evap?) SST", CP * (mom["lprec"] + mom["fprec"] + mom["melt"] + mom["evap"])[:, sel] * sstk),
                 ("cp fresh_ai SST", CP * fresh[:, sel] * sstk)):
        d = pme - f
        s = (pme * f * a[sel]).sum() / (f * f * a[sel]).sum().clamp_min(1e-30)
        print(f"   pme vs {n:34s}: rms {rms(f, sel):.4g}; rel rms err {rms(d, sel) / max(rms(pme, sel), 1e-30):.3e}; best scale {s.item():.4f}", flush=True)
