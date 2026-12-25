"""Per tracer cell, ACCESS-OM2's largest |u| and |v| at 1.5 h (snapshots, averaged onto the tracer cells as the ingest
does), 1970-1980: one month file per worker -> velocity_stats.pt (2, N) max |u|, max |v| over the ocean cells."""
import sys, glob, numpy as np, netCDF4, torch
from multiprocessing import Pool
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
ROOT = "/scratch/pawsey0364/txs156/OM2-emulator"
oc = np.flatnonzero(np.load(ROOT + "/research/joint/vbound/tmask.npy").ravel())


def one(path):
    with netCDF4.Dataset(path) as d:
        d.set_auto_mask(False)
        out = []
        for k in ("usurf", "vsurf"):
            x = np.asarray(d[k][:], dtype=np.float32)
            x[np.abs(x) > 1e19] = np.nan
            out.append(np.nanmax(np.abs(nat.u_to_t(x).reshape(len(x), -1)[:, oc]), axis=0))
    return np.stack(out)


if __name__ == "__main__":
    files = sorted(f for y in range(1970, 1981) for f in glob.glob(f"{ROOT}/rerun/{y}/ocean/ocean_step_snap__{y}_*.nc"))
    print(len(files), "files", flush=True)
    with Pool(16) as p:
        parts = p.map(one, files)
    mx = np.nanmax(np.stack(parts), axis=0)
    torch.save({"max_abs": torch.from_numpy(np.nan_to_num(mx)).float(), "years": (1970, 1980)},
               ROOT + "/research/joint/vbound/velocity_stats.pt")
    print("max |u| m/s: median %.3f p99 %.3f max %.3f; |v|: median %.3f p99 %.3f max %.3f" % (
        np.median(mx[0]), np.percentile(mx[0], 99), mx[0].max(), np.median(mx[1]), np.percentile(mx[1], 99), mx[1].max()))
