import numpy as np, netCDF4, multiprocessing as mp
R = "/scratch/pawsey0364/txs156/OM2-emulator/rerun/"
def f(y):
    with netCDF4.Dataset(R + f"{y}/ocean/ocean_step_flux__{y}_05.nc") as g: o = [np.ma.filled(g[k][:], 0).astype(np.float64) for k in ("tau_x", "tau_y")]
    return y, [(float(np.abs(x).max()), tuple(int(v) for v in np.unravel_index(np.abs(x).argmax(), x.shape)), bool(np.isfinite(x).all())) for x in o]
if __name__ == "__main__":
    with mp.Pool(49) as p: r = p.map(f, range(1970, 2019), 1)
    r.sort(key=lambda t: -max(t[1][0][0], t[1][1][0])); print("WIND largest May stresses (N/m2; step, j, i):", r[:4], "smallest of the years' largest", r[-1])
