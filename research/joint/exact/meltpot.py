"""What MOM sends CICE as frzmlt (freeze/melt potential): CICE frzmlt_1 at record k vs MOM's state at the end of step
k-1 (native/year_1970.pt). Jan (output000) and Jul (output002) 1970."""
import glob, sys
import numpy as np, netCDF4, torch
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
R = "/scratch/pawsey0364/txs156/OM2-emulator"
oc = np.flatnonzero(np.load(f"{R}/research/joint/vbound/tmask.npy").ravel())
yr = torch.load(f"{R}/native/year_1970.pt", weights_only=False, mmap=True)
w = torch.load(f"{R}/cache/coupler_weather_all_v1.pt", weights_only=False, mmap=True)
months = list(w["months"]); tcm = w["top_cell_mass"]
for seg, mon, k0 in (("output000", "1970-01", 30 * 16), ("output002", "1970-07", (181 + 10) * 16)):
    f = [p for p in sorted(glob.glob(f"{R}/rerun_step/{seg}/ice/OUTPUT/iceh_inst.*.nc")) if ".tmp" not in p][0]
    d = netCDF4.Dataset(f); d.set_auto_mask(False)
    seg_start = 0 if seg == "output000" else (31 + 28 + 31 + 30 + 31 + 30) * 16
    r0 = k0 - seg_start; n = 160
    fz = np.asarray(d["frzmlt_1"][r0:r0 + n]).reshape(n, -1)[:, oc].astype(np.float64)
    sst_c = np.asarray(d["sst_1"][r0:r0 + n]).reshape(n, -1)[:, oc].astype(np.float64)
    st = yr["state"][k0 - 1:k0 - 1 + n].numpy()
    sst, sss = st[:, 2], st[:, 3]
    m1 = tcm[months.index(mon)].double().numpy()[None]
    tf = nat.FREEZING_SLOPE * sss
    pot = (tf - sst) * nat.CP0 * m1 / nat.STEP_SECONDS
    ok = np.isfinite(fz) & (np.abs(fz) < 1e19)
    print(f"{mon}: CICE sst vs MOM sst(k-1) max diff {np.nanmax(np.abs(sst_c - sst)[ok]):.2e}")
    neg = ok & (fz < 0)
    pos = ok & (fz > 0)
    rel = lambda a, b: np.sqrt(((a - b) ** 2).mean() / (b ** 2).mean())
    print(f"  melt cells {neg.sum()}: frzmlt pct 1/50/99 {np.percentile(fz[neg], [1, 50, 99]).round(1)}")
    print(f"  uncapped pot vs frzmlt (melt cells): rel {rel(pot[neg], fz[neg]):.3g}; ratio median {np.median(fz[neg] / pot[neg]):.5f}")
    for cap in (-200.0, -1000.0):
        print(f"  capped {cap}: rel {rel(np.maximum(pot[neg], cap), fz[neg]):.3g}")
    # best-fit scale for (tf - sst) -> depth
    x = (tf - sst)[neg]; y = fz[neg]
    a = (x * y).sum() / (x * x).sum()
    print(f"  fit frzmlt = a (Tf - SST): a/(cp*m1/dt) median {np.median(a / (nat.CP0 * m1[0][np.nonzero(neg)[1]] / nat.STEP_SECONDS)):.5f}")
    e = np.abs(pot - fz)[neg]; print(f"  |pot - frzmlt| pct 50/90/99/max {np.percentile(e, [50, 90, 99, 100]).round(4)}")
    print(f"  freeze cells {pos.sum()}: frzmlt pct 50/99 {np.percentile(fz[pos], [50, 99]).round(2)}")
    fh = np.nan_to_num(np.asarray(d["fhocn_ai_1"][r0:r0 + n]).reshape(n, -1)[:, oc].astype(np.float64))
    deep = neg & (fz < -200)
    print(f"  where frzmlt < -200 ({deep.sum()}): fhocn_ai < -200 fraction {(fh[deep] < -200).mean():.4f}, min fhocn_ai {fh[deep].min():.1f}")
