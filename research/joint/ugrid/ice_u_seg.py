"""ingest_ice_u.py for one quarter (segment q of the year) -> ice/ugrid/icevel_YYYY_q.npy; then `join` makes icevel_YYYY.pt"""
import sys, numpy as np, netCDF4 as nc, torch, time
sys.path.insert(0, "/scratch/pawsey0364/txs156/OM2-emulator/research/ice")
import ingest as I
year, q = int(sys.argv[1]), sys.argv[2]
D = I.ROOT / "ice" / "ugrid"
ref = torch.load(I.OUT / f"ice_year_{year}.pt", weights_only=False, mmap=True)
if q == "join":
    parts = [np.load(D / f"icevel_{year}_{k}.npy") for k in range(4)]
    state = torch.from_numpy(np.concatenate(parts))
    assert state.shape[0] == ref["state"].shape[0], (state.shape, ref["state"].shape)
    torch.save({"state": state}, D / f"icevel_{year}.pt.tmp"); (D / f"icevel_{year}.pt.tmp").rename(D / f"icevel_{year}.pt")
    print("joined", state.shape); sys.exit()
q = int(q); t0 = time.time()
cells = ref["cells"].numpy()
segs = I.segments(year)
n0 = 0
for s in segs[:q]:
    with nc.Dataset([p for p in sorted((s / "ice" / "OUTPUT").glob("iceh_inst.*.nc")) if ".tmp" not in p.name][0]) as ds:
        n0 += len(ds["time"])
f = [p for p in sorted((segs[q] / "ice" / "OUTPUT").glob("iceh_inst.*.nc")) if ".tmp" not in p.name][0]
with nc.Dataset(f) as ds:
    x = []
    for k in ("uvel_1", "vvel_1"):
        v = ds[k]; v.set_auto_mask(False); a = np.asarray(v[:]).astype(np.float32); a[np.abs(a) > 1e19] = np.nan; x.append(a)
    x = np.stack(x, 1)
t = I.u_to_t(x).reshape(len(x), 2, -1)[:, :, cells]
err = np.abs(np.nan_to_num(t) - ref["state"][n0:n0 + len(x), 16:18].numpy()).max()
assert err < 1e-5, err
np.save(D / f"icevel_{year}_{q}.npy", np.nan_to_num(x.reshape(len(x), 2, -1)[:, :, cells]))
print(f"q{q}: {len(x)} steps from {n0}, check {err:.1e}, {time.time() - t0:.0f} s", flush=True)
