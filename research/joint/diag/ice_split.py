"""Why the free run's Arctic winter ice cover fails to grow: from the drifted state (START, the no-memory epoch-3 free
run's test state) and from ACCESS-OM2/CICE's state on the same day, DAYS days of the joint step, the ice volume and
area changes split into thermodynamic and dynamic (fast.FastJoint's split) by Arctic sector, against CICE's own
dvidtt / dvidtd over the same days and its area change."""
import os, sys, numpy as np, torch, netCDF4
os.environ.setdefault("MODE", "eval")
sys.path.insert(0, "/scratch/pawsey0364/txs156/OM2-emulator/research/joint")
import full as F, train as T, fast
from train import nat, npl
R = "/scratch/pawsey0364/txs156/OM2-emulator"
DAYS, START = int(os.environ.get("DAYS", "30")), os.environ.get("START", "state_test_1410.pt")
device = torch.device("cuda", 0); torch.cuda.set_device(device); torch.manual_seed(0)
grid, normalisation, step, ice, joint, *_ = F.build(device)
s = torch.load(F.RUN / "best.pt", map_location=device, weights_only=False)
T.load_noisy(step.network.tendency_network, {k[len("tendency_network."):]: v for k, v in s["network"].items()})
T.load_noisy(ice.unet, s["ice"])
joint.core = joint._core
joint.diag = {}
c = step.coupler
st = torch.load(F.RUN / START, map_location=device, weights_only=False)
day0 = F.day_of("2005-02-01") + st["day"]
date0 = np.datetime64(f"{nat.FIRST_YEAR}-01-01") + np.timedelta64(int(day0), "D")
yr = int(str(date0)[:4])
data = F.Data([yr - 1, yr, yr + 1], grid, normalisation, device)
loader = T.JointLoader(data, npl.GridTables(grid, device), device)
tm = data.true_start(torch.tensor([day0]), c.to_grid)
l2, t_fz, t_parts = data.ice_start(torch.tensor([day0]), device)
m = st["memory"]
memory = nat.NativeMemory(torch.cat([m.last2, tm.last2.to(m.last2.dtype)]), torch.cat([m.ring, tm.ring.to(m.ring.dtype)]),
                          torch.cat([m.day_sum, tm.day_sum.to(m.day_sum.dtype)]), m.phase)
ice_prev = torch.cat([st["ice_prev"], l2[:, :18].to(st["ice_prev"].dtype)])
ice_cur = torch.cat([st["ice_cur"], l2[:, 18:].to(st["ice_cur"].dtype)])
parts = torch.cat([st["parts"], t_parts.to(st["parts"].dtype)])
frazil = torch.cat([st["frazil"], t_fz.to(st["frazil"].dtype)])
area_start = fast.ice_fields(ice_cur.double())[:, :2]
split = 0
loader.request(torch.tensor([day0, day0]))
with torch.no_grad():
    for day in range(DAYS):
        di = loader.get()
        if day + 1 < DAYS:
            loader.request(torch.tensor([day0 + day + 1] * 2))
        blocks = memory.ring.unflatten(1, (2, nat.MEMORY_BLOCK_DAYS)).mean(2)
        for k in range(nat.STEPS_PER_DAY):
            inputs = npl.step_inputs(di, k)
            with torch.autocast("cuda", dtype=torch.float16):
                pred, ice_new, parts, sp, frazil = joint(memory.last2, blocks, ice_prev, ice_cur, parts, frazil, inputs)
            split = split + sp.double()
            memory = memory.advance(pred.float(), inputs["steps"], c)
            ice_prev, ice_cur = ice_cur, ice_new
area_end = fast.ice_fields(ice_cur.double())[:, :2]
# CICE's own over the same days
cells = grid.ocean_cells
with netCDF4.Dataset(f"{R}/rerun/1970/ocean/ocean_grid.nc") as d:
    d.set_auto_mask(False)
    A = np.asarray(d["area_t"][:]).ravel()[cells]; lat = np.asarray(d["geolat_t"][:]).ravel()[cells]
    lon = (np.asarray(d["geolon_t"][:]).ravel()[cells] + 360) % 360
tt = td = 0
for i in range(DAYS):
    dt = date0 + np.timedelta64(i, "D")
    with netCDF4.Dataset(f"{R}/rerun/{str(dt)[:4]}/ice/OUTPUT/iceh.{dt}.nc") as d:
        d.set_auto_mask(False)
        g = lambda v: np.nan_to_num(np.asarray(d[v][0]).ravel()[cells], nan=0.0, posinf=0.0, neginf=0.0)
        tt, td = tt + g("dvidtt"), td + g("dvidtd")
tt, td = np.where(np.abs(tt) > 1e10, 0, tt) / 100, np.where(np.abs(td) > 1e10, 0, td) / 100     # cm/day summed -> m
end_truth = data.ice_start(torch.tensor([day0 + DAYS]), device)[0][:, 18:]
cice_area_change = (fast.ice_fields(end_truth.double())[0, 0] - fast.ice_fields(l2[:, 18:].double())[0, 0]).cpu().numpy()
sp, a0, a1 = split.cpu().numpy(), area_start.cpu().numpy(), area_end.cpu().numpy()
sectors = [("Arctic >60N", lat > 60), ("Barents/Kara", (lat > 60) & (lon >= 15) & (lon < 90)),
           ("Siberian", (lat > 60) & (lon >= 90) & (lon < 180)), ("Pacific/Beaufort", (lat > 60) & (lon >= 180) & (lon < 240)),
           ("Canada/CAA", (lat > 60) & (lon >= 240) & (lon < 300)), ("Greenland/Nordic", (lat > 60) & ((lon >= 300) | (lon < 15)))]
print(f"{START}: {date0} + {DAYS} days, weights epoch {s['epoch']}. Volume km3, area 10^3 km2 (sums over the sector)")
print(f"{'':18s} {'row':8s} {'area0':>7s} {'thermoA':>8s} {'dynA':>7s} {'dA':>7s}   {'vol0':>6s} {'thermoV':>8s} {'dynV':>7s}")
for n, msk in sectors:
    for r, lab in ((0, "drifted"), (1, "true")):
        f = lambda x: (x[msk] * A[msk]).sum()
        print(f"{n:18s} {lab:8s} {f(a0[r, 0]) / 1e9:7.0f} {f(sp[r, 2]) / 1e9:8.0f} {f(sp[r, 3]) / 1e9:7.0f} "
              f"{f(a1[r, 0] - a0[r, 0]) / 1e9:7.0f}   {f(a0[r, 1]) / 1e9:6.0f} {f(sp[r, 0]) / 1e9:8.0f} {f(sp[r, 1]) / 1e9:7.0f}")
    f = lambda x: (x[msk] * A[msk]).sum()
    na = joint.diag.get("new_area")
    if na is not None:
        na = na.cpu().numpy()
        print(f"{n:18s} {'rule +A':8s} drifted {f(na[0]) / 1e9:6.0f}  true {f(na[1]) / 1e9:6.0f}  (area the open-water rule added)")
    print(f"{n:18s} {'CICE':8s} {'':7s} {'':8s} {'':7s} {f(cice_area_change) / 1e9:7.0f}   {'':6s} {f(tt) / 1e9:8.0f} {f(td) / 1e9:7.0f}")
