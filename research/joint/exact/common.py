import glob, numpy as np, netCDF4
def open_seg(seg):
    f = [p for p in sorted(glob.glob(f"/scratch/pawsey0364/txs156/OM2-emulator/rerun_step/output{seg:03d}/ice/OUTPUT/iceh_inst.*.nc")) if ".tmp" not in p][0]
    d = netCDF4.Dataset(f); d.set_auto_mask(False); return d
def reader(d, k0, k1):
    def g(k, cat=None, lag=0):
        v = d[k]; s = slice(k0 + lag, k1 + lag)
        x = np.asarray(v[s] if cat is None else v[s, cat]).astype(np.float64)
        x[np.abs(x) > 1e19] = np.nan
        return x
    return g
