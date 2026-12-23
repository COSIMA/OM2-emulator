"""frzmlt with MOM's instantaneous top-cell mass under z* (input.nml vertical_coordinate = 'zstar'):
dzt_top = dzt0 (1 + eta / ht), so m1(t) = m1_month (1 + eta(t)/ht) / (1 + <eta>_month/ht)  (Boussinesq rho0 dzt).
Against CICE frzmlt_1 at record k (MOM state at the end of k-1). Jan (output000) and Jul (output002) 1970."""
import glob, sys
import numpy as np, netCDF4, torch
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
R = "/scratch/pawsey0364/txs156/OM2-emulator"
oc = np.flatnonzero(np.load(f"{R}/research/joint/vbound/tmask.npy").ravel())
yr = torch.load(f"{R}/native/year_1970.pt", weights_only=False, mmap=True)
eta = torch.load(f"{R}/native/ugrid/eta_1970.pt", weights_only=False, mmap=True)
print("eta first_step", int(eta["first_step"]), "year first_step", int(yr["first_step"]), "eta state", tuple(eta["state"].shape))
w = torch.load(f"{R}/cache/coupler_weather_all_v1.pt", weights_only=False, mmap=True)
months = list(w["months"]); tcm = w["top_cell_mass"]
ht = netCDF4.Dataset(f"{R}/rerun_step/output000/ocean/ocean_grid.nc")["ht"][:].filled(0).ravel()[oc].astype(np.float64)
rel = lambda a, b: np.sqrt(((a - b) ** 2).mean() / (b ** 2).mean())
mstart = {"1970-01": 0, "1970-07": (31 + 28 + 31 + 30 + 31 + 30) * 16}
mlen = {"1970-01": 31 * 16, "1970-07": 31 * 16}
for seg, mon, k0 in (("output000", "1970-01", 30 * 16), ("output002", "1970-07", (181 + 10) * 16)):
    f = [p for p in sorted(glob.glob(f"{R}/rerun_step/{seg}/ice/OUTPUT/iceh_inst.*.nc")) if ".tmp" not in p][0]
    d = netCDF4.Dataset(f); d.set_auto_mask(False)
    seg_start = 0 if seg == "output000" else mstart["1970-07"]
    r0 = k0 - seg_start; n = 160
    fz = np.asarray(d["frzmlt_1"][r0:r0 + n]).reshape(n, -1)[:, oc].astype(np.float64)
    st = yr["state"][k0 - 1:k0 - 1 + n].numpy()
    sst, sss = st[:, 2], st[:, 3]
    e = eta["state"][k0 - 1:k0 - 1 + n].double().numpy()
    s0 = mstart[mon]; em = eta["state"][s0:s0 + mlen[mon]].double().mean(0).numpy()[None]
    m1 = tcm[months.index(mon)].double().numpy()[None]
    pot = lambda m: (nat.FREEZING_SLOPE * sss - sst) * nat.CP0 * m / nat.STEP_SECONDS
    neg = np.isfinite(fz) & (np.abs(fz) < 1e19) & (fz < 0)
    m_inst = m1 * (1 + e / ht[None]) / (1 + em / ht[None])
    print(f"{mon}: monthly m1 rel {rel(pot(m1)[neg], fz[neg]):.3e}; z* instantaneous rel {rel(pot(m_inst)[neg], fz[neg]):.3e}; "
          f"|err| p99 {np.percentile(np.abs(pot(m1) - fz)[neg], 99):.3g} -> {np.percentile(np.abs(pot(m_inst) - fz)[neg], 99):.3g} W/m2")
    # what dzt0 is implied (rho0 1035): m1_month / (rho0 (1 + <eta>/ht))
    dz0 = (m1 / (1035.0 * (1 + em / ht[None])))[0]
    print(f"   implied dzt0 (rho0 1035): median {np.median(dz0):.4f} m, pct 1/99 {np.percentile(dz0, [1, 99]).round(4)}")
    # direct form m1 = rho0 dzt0 (1 + eta/ht) with dzt0 = median
    m_dir = 1035.0 * np.median(dz0) * (1 + e / ht[None])
    print(f"   rho0 dzt0_median (1 + eta/ht): rel {rel(pot(m_dir)[neg], fz[neg]):.3e}")
    if mon == "1970-07":
        r = np.abs(pot(m_dir) - fz) / np.abs(fz)
        bad = neg & (r > 1e-4)
        print(f"   July: cells with rel err > 1e-4: {bad.sum()} of {neg.sum()}; their |frzmlt| median {np.median(np.abs(fz[bad])):.3g}; "
              f"ratio frzmlt/pot median {np.median((fz / pot(m_dir))[bad]):.4f}; lat median {np.median(np.abs(np.broadcast_to(netCDF4.Dataset(f'{R}/rerun_step/output000/ocean/ocean_grid.nc')['geolat_t'][:].filled(0).ravel()[oc], fz.shape))[bad]):.1f}")
        print(f"   Tf - SST at bad: median {np.median((nat.FREEZING_SLOPE * sss - sst)[bad]):.4f}; frazil-ish (fz>0 neighbours?) aice {np.median(np.asarray(d['aice_1'][r0:r0+n]).reshape(n,-1)[:, oc][bad]):.3f}")
        ks = np.nonzero(bad)[0]; print(f"   bad steps: unique {np.unique(ks)[:20]} count by step {np.bincount(ks)[:20]}")
        big = neg & (r > 1e-2)
        lat = np.broadcast_to(netCDF4.Dataset(f'{R}/rerun_step/output000/ocean/ocean_grid.nc')['geolat_t'][:].filled(0).ravel()[oc], fz.shape)
        print(f"   rel err > 1e-2: {big.sum()} cell-steps in {np.unique(np.nonzero(big)[1]).size} cells; lat of those {np.percentile(lat[big], [1, 50, 99]).round(1)}; "
              f"ratio frzmlt/pot pct 1/50/99 {np.percentile((fz / pot(m_dir))[big], [1, 50, 99]).round(3)}; ht median {np.median(np.broadcast_to(ht[None], fz.shape)[big]):.0f}")
        ok2 = neg & ~big
        print(f"   without them: rel {rel(pot(m_dir)[ok2], fz[ok2]):.3e}")
