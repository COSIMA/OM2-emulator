"""
CICE's ice-ocean stress on the t-cells, per ice area, as its coupler uses it -> ice/strocnT_YYYY.pt (S, 2, N) float32
at the ocean emulator's cells, the record convention of ice_year_YYYY.pt (record k = step k).

    strocnT = to_tgrid(strocn / aiu),  aiu = to_ugrid(aice)        (CICE ice_dyn; tarea / uarea weighted, land 0)

The coupler sends  (1 - aice) strair_ocn - aice strocnT  (cpl_forcing_handler.F90), then on alternate steps
to_ugrid of it (CICE_RunMod.F90: t2ugrid_vector only when it receives the atmosphere). That recipe reproduces MOM's
tau at every ocean u-cell to 0.18% (research/coupling/stress_test14.py, January 1970). ice_year's strocnx, strocny
are CICE's u-cell stress averaged onto the t-cells (ingest.u_to_t), not this.

    python strocnT.py YEAR
"""
import sys
import time
import numpy as np
import netCDF4 as nc
import torch
from ingest import ROOT, OUT, segments

north = lambda a: np.concatenate([a[..., 1:, :], a[..., -1:, :]], -2)
south = lambda a: np.concatenate([a[..., :1, :], a[..., :-1, :]], -2)
east = lambda a: np.roll(a, -1, -1)
west = lambda a: np.roll(a, 1, -1)


def main(year):
    t0 = time.time()
    cells = torch.load(OUT / f"ice_year_{year}.pt", weights_only=False, mmap=True)["cells"].numpy()
    parts = []
    for seg in segments(year):
        f = [p for p in sorted((seg / "ice" / "OUTPUT").glob("iceh_inst.*.nc")) if ".tmp" not in p.name]
        assert len(f) == 1, f
        with nc.Dataset(f[0]) as ds:
            ds.set_auto_mask(False)
            ta, ua = (np.asarray(ds[k][:], np.float64) for k in ("tarea", "uarea"))
            g = lambda n: (lambda x: np.where(np.abs(x) > 1e19, 0.0, x))(np.asarray(ds[n][:], np.float64))
            aice, sx, sy = g("aice_1"), g("strocnx_1"), g("strocny_1")
        x0 = aice * ta
        aiu = 0.25 * (x0 + east(x0) + north(x0) + north(east(x0))) / ua
        out = []
        for s in (sx, sy):
            with np.errstate(invalid="ignore", divide="ignore"):
                per = np.where(aiu > 0, s / aiu, 0.0) * ua
            t = 0.25 * (per + west(per) + south(per) + south(west(per))) / ta
            out.append(t.reshape(len(t), -1)[:, cells])
        parts.append(np.stack(out, 1).astype(np.float32))
        print(f"{seg.name}: {parts[-1].shape[0]} records, {time.time() - t0:.0f} s", flush=True)
    x = torch.from_numpy(np.concatenate(parts))
    S = torch.load(OUT / f"ice_year_{year}.pt", weights_only=False, mmap=True)["state"].shape[0]
    assert x.shape[0] == S, (x.shape, S)
    assert torch.isfinite(x).all()
    torch.save({"strocnT": x.contiguous()}, OUT / f"strocnT_{year}.pt.tmp")
    (OUT / f"strocnT_{year}.pt.tmp").rename(OUT / f"strocnT_{year}.pt")
    print(f"{year}: {tuple(x.shape)}, rms {x.pow(2).mean().sqrt():.4g} N/m2, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
