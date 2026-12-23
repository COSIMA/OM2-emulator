"""Open-water stress, compared at MOM's own u-cells (its raw tau_x, tau_y, no back-averaging), ice-free tropics,
January 1970 days 10-25 (MOM step k+1 vs CICE's step k on record k // 2). Our t-cell bulk stress goes t -> u once.
One input or operator swapped at a time:
  winds     atm_1970.pt (float16, our remap)  |  a fresh float32 remap of the raw JRA55-do uas, vas (same patch weights)
  currents  CICE's uocn, vocn put on t unweighted (ingest.u_to_t, now)  |  tarea-weighted  |  none
  t -> u    plain 4-cell mean  |  tarea-weighted"""
import sys
import numpy as np, netCDF4 as nc, torch, scipy.sparse as sp
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
sys.path.insert(0, "/scratch/pawsey0364/txs156/OM2-emulator/research/ice")
from Experiment.coupler import open_ocean_fluxes
R = "/scratch/pawsey0364/txs156/OM2-emulator"
ice = torch.load(f"{R}/ice/ice_year_1970.pt", weights_only=False, mmap=True)
cells = ice["cells"].numpy()
K = np.arange(160, 400)
H, W = 300, 360
f = nc.Dataset(f"{R}/rerun_step/output000/ice/OUTPUT/iceh_inst.1970-01.nc"); f.set_auto_mask(False)
gk = lambda n: np.where(np.abs(f[n][K]) > 1e19, np.nan, f[n][K]).astype(np.float64)
ta = np.asarray(f["tarea"][:], np.float64)
tlat = np.asarray(f["TLAT"][:], np.float64)
aice = np.nan_to_num(gk("aice_1"))
sst = gk("sst_1")
uo_u, vo_u = gk("uocn_1"), gk("vocn_1")                       # on u-corners (NE of t)
def u_to_t(x, w=None):        # mean of the 4 u-corners around t (j,i): (j,i), (j,i-1), (j-1,i), (j-1,i-1)
    south = lambda a: np.concatenate([np.full_like(a[..., :1, :], np.nan), a[..., :-1, :]], -2)
    c = np.stack([x, np.roll(x, 1, -1), south(x), south(np.roll(x, 1, -1))])
    if w is None:
        n = np.isfinite(c).sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(n > 0, np.nansum(c, 0) / np.maximum(n, 1), np.nan)
    wc = np.stack([w, np.roll(w, 1, -1), south(w), south(np.roll(w, 1, -1))])[:, None] * np.isfinite(c)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nansum(c * wc, 0) / wc.sum(0)
uarea = np.asarray(f["uarea"][:], np.float64)
currents = {"u_to_t": (u_to_t(uo_u), u_to_t(vo_u)), "weighted": (u_to_t(uo_u, uarea), u_to_t(vo_u, uarea)), "none": (0 * sst, 0 * sst)}
# winds
atm = torch.load(f"{R}/ice/atm_1970.pt", weights_only=False, mmap=True)["records"]
rec = atm[torch.as_tensor(K) // 2].double().numpy()                    # (T, 9, N)
full = lambda x: (lambda g: (g.__setitem__((slice(None), cells), x), g)[1].reshape(len(K), H, W))(np.full((len(K), H * W), np.nan))
with nc.Dataset(f"{R}/data/jra_flux/rmp_jra55_cice_patch.nc") as w:
    src, dst = np.asarray(w["src_address"][:]) - 1, np.asarray(w["dst_address"][:]) - 1
    M = sp.csr_matrix((np.asarray(w["remap_matrix"][:])[:, 0], (dst, src)), shape=(int(w.dimensions["dst_grid_size"].size), int(w.dimensions["src_grid_size"].size)))
raw = {}
for v in ("uas", "vas"):
    with nc.Dataset(f"{R}/data/jra_flux/{v}_input4MIPs_atmosphericState_OMIP_MRI-JRA55-do-1-4-0_gr_197001010000-197012312100.nc") as d:
        x = np.asarray(d[v][np.unique(K // 2)], np.float64).reshape(len(np.unique(K // 2)), -1)
    y = (M @ x.T).T
    raw[v] = y[np.searchsorted(np.unique(K // 2), K // 2)].reshape(len(K), H, W)
winds = {"float16 cache": (full(rec[:, 2]), full(rec[:, 3])), "float32 remap": (raw["uas"], raw["vas"])}
tas, huss, psl = full(rec[:, 0] + 273.15), full(rec[:, 1] / 1000), full(rec[:, 4] / 0.01 + 101325)
def bulk(u, v, uo, vo):
    t = lambda a: torch.from_numpy(np.nan_to_num(a))
    out = open_ocean_fluxes(t(tas)[:, None], t(huss)[:, None], t(u)[:, None], t(v)[:, None], t(psl)[:, None],
                            t(sst + 273.15)[:, None], t(uo)[:, None], t(vo)[:, None])[:, :, 0]
    return out[:, 2].numpy(), out[:, 3].numpy()
def t_to_u(x, w=None):
    north = lambda a: np.concatenate([a[..., 1:, :], np.full_like(a[..., :1, :], np.nan)], -2)
    c = np.stack([x, np.roll(x, -1, -1), north(x), north(np.roll(x, -1, -1))])
    wc = np.ones_like(c) if w is None else np.stack([w, np.roll(w, -1, -1), north(w), north(np.roll(w, -1, -1))])[:, None] * np.ones_like(c)
    ok = np.isfinite(c).all(0)
    return np.where(ok, (np.nan_to_num(c) * wc).sum(0) / wc.sum(0), np.nan)
with nc.Dataset(f"{R}/rerun_step/output000/ocean/ocean_step_flux__1970_01.nc") as ds:
    ds.set_auto_mask(False)
    mom = {k: np.where(np.abs(ds[k][K[0] + 1:K[-1] + 2]) > 1e19, np.nan, ds[k][K[0] + 1:K[-1] + 2]).astype(np.float64) for k in ("tau_x", "tau_y")}
ice_free = (aice.max(0) == 0)
ulat = t_to_u(tlat[None])[0]
sel = np.isfinite(ulat) & (np.abs(ulat) < 20) & (t_to_u(ice_free[None].astype(float))[0] == 1)
def report(name, tx, ty, w=None):
    out = []
    for k, p in (("tau_x", tx), ("tau_y", ty)):
        pu, m = t_to_u(p, w)[:, sel], mom[k][:, sel]
        ok = np.isfinite(pu) & np.isfinite(m)
        out.append(f"{k} {np.sqrt(((m - pu)[ok] ** 2).mean() / (m[ok] ** 2).mean()):.2%} (slope {(m[ok] * pu[ok]).sum() / (pu[ok] ** 2).sum():.4f})")
    print(f"{name:45s} " + ", ".join(out), flush=True)
base = bulk(*winds["float16 cache"], *currents["u_to_t"])
report("now: float16 winds, u_to_t currents, plain", *base)
report("t -> u tarea-weighted", *base, w=ta)
report("float32 winds", *bulk(*winds["float32 remap"], *currents["u_to_t"]))
report("currents tarea-weighted", *bulk(*winds["float16 cache"], *currents["weighted"]))
report("no currents", *bulk(*winds["float16 cache"], *currents["none"]))
report("float32 winds + weighted currents + weighted", *bulk(*winds["float32 remap"], *currents["weighted"]), w=ta)
print("u-cells compared:", int(sel.sum()))
