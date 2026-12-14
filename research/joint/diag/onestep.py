"""One day (16 steps) of the trained joint emulator from ACCESS-OM2 / CICE's exact state, against the truth, variable
by variable and fold row by fold row: a sign convention wrong at the tripole fold for some variable shows as its
change anti-correlated with the truth's on the fold rows only.
Ocean: the change over the day of each of the 6 state fields (z), emulator vs ACCESS-OM2 (end of the day's last step).
Ice: the 18 state channels summed as area / volume / snow, and the 6 to-ocean parts (incl. the stress aice strocnT),
emulator vs CICE at the day's last step."""
import os, sys, numpy as np, torch
os.environ.setdefault("MODE", "eval")
sys.path.insert(0, "/scratch/pawsey0364/txs156/OM2-emulator/research/joint")
import full as F, train as T
from train import nat, npl, icep

device = torch.device("cuda", 0)
torch.cuda.set_device(device)
torch.manual_seed(0)
grid, normalisation, step, ice, joint, *_ = F.build(device)
s = torch.load(F.RUN / "best.pt", map_location=device, weights_only=False)
T.load_noisy(step.network.tendency_network, {k[len("tendency_network."):]: v for k, v in s["network"].items()})
T.load_noisy(ice.unet, s["ice"])
dates = ["2005-02-01", "2005-03-15", "2005-05-01", "2005-06-15", "2005-08-01", "2005-09-15", "2005-11-01", "2005-12-15"]
days = torch.tensor([F.day_of(x) for x in dates])
data = F.Data([2004, 2005, 2006], grid, normalisation, device)
loader = T.JointLoader(data, npl.GridTables(grid, device), device)
c = step.coupler

stT = torch.load(T.ROOT / "ice" / "strocnT_2005.pt", weights_only=False, mmap=True)["strocnT"]   # (S, 2, N) CICE
y0 = nat.year_start_step(2005)


def run_day(prescribe):
    """one day from the truth; prescribe: the ice-ocean stress the ocean gets (parts 4, 5: aice strocnT) is CICE's
    of the step before (strocnT_2005.pt x the ice's own aice), not the ice network's"""
    memory = data.true_start(days, c.to_grid)
    l2, frazil, parts = data.ice_start(days, device)
    ice_prev, ice_cur = l2[:, :18], l2[:, 18:]
    start_oc, start_ice = c.at_ocean(memory.last2[:, -6:]).float(), ice_cur.float().clone()
    loader.request(days)
    di = loader.get()
    blocks = memory.ring.unflatten(1, (2, nat.MEMORY_BLOCK_DAYS)).mean(2)
    with torch.no_grad():
        for k in range(nat.STEPS_PER_DAY):
            inputs = npl.step_inputs(di, k)
            if prescribe:
                rows = (inputs["steps"] - 1 - y0).cpu()
                a = ice_cur[:, icep.A].sum(1).clamp(0, 1).float()
                parts = parts.clone()
                parts[:, 4:6] = a[:, None] * stT[rows].to(device).float()
            with torch.autocast("cuda", dtype=torch.float16):
                pred, ice_new, parts, _, frazil = joint(memory.last2, blocks, ice_prev, ice_cur, parts, frazil, inputs)
            pred = pred.float()
            memory = memory.advance(pred, inputs["steps"], c)
            ice_prev, ice_cur = ice_cur, ice_new
    return start_oc, start_ice, c.at_ocean(pred).float(), ice_cur.float(), parts.float()


torch.manual_seed(0)
start_oc, start_ice, end_oc, end_ice, end_parts = run_day(False)
torch.manual_seed(0)
_, _, end_oc_p, _, _ = run_day(True)
true_oc = c.at_ocean(data.true_start(days + 1, c.to_grid).last2[:, -6:]).float()
tl2, _, true_parts = data.ice_start(days + 1, device)
true_ice, true_parts = tl2[:, 18:].float(), true_parts.float()

H, W = grid.mask.shape
jj, ii = np.divmod(grid.ocean_cells, W)
lat = grid.latitude[jj]
regions = {"j=299": jj == 299, "j=298": jj == 298, "j=297": jj == 297, "Arctic j<297": (lat > 65) & (jj < 297),
           "global": np.ones_like(jj, bool)}
regions = {k: torch.as_tensor(v, device=device) for k, v in regions.items()}


def stats(e, t):
    """e, t: (B, N) emulator and truth; -> correlation, sign agreement, rms(e - t) / rms(t)"""
    e, t = e.flatten().double(), t.flatten().double()
    ok = torch.isfinite(e) & torch.isfinite(t)
    e, t = e[ok], t[ok]
    corr = float(((e - e.mean()) * (t - t.mean())).mean() / (e.std() * t.std() + 1e-30))
    agree = float(((e * t) > 0).double().mean())
    rel = float((e - t).pow(2).mean().sqrt() / (t.pow(2).mean().sqrt() + 1e-30))
    return corr, agree, rel


def table(title, fields):
    print(f"\n{title}   (corr  sign-agree  rms-err/rms-truth)")
    print(f"{'':12s}" + "".join(f"{r:>24s}" for r in regions))
    for name, (e, t) in fields.items():
        print(f"{name:12s}" + "".join("{:>9.2f} {:5.2f} {:7.2f}".format(*stats(e[:, m], t[:, m]))
                                      for m in regions.values()))


names = ["heat", "salt", "SST", "SSS", "u", "v"]
table("OCEAN: change over the day (z), emulator vs ACCESS-OM2",
      {n: (end_oc[:, v] - start_oc[:, v], true_oc[:, v] - start_oc[:, v]) for v, n in enumerate(names)})
table("OCEAN: state at the end of the day (z)",
      {n: (end_oc[:, v], true_oc[:, v]) for v, n in enumerate(names)})
agg = lambda x: {"area": x[:, icep.A].sum(1), "volume": x[:, icep.V].sum(1), "snow": x[:, icep.S].sum(1)}
ea, ta, sa = agg(end_ice), agg(true_ice), agg(start_ice)
table("ICE: change over the day, emulator vs CICE", {n: (ea[n] - sa[n], ta[n] - sa[n]) for n in ea})
table("ICE: to-ocean parts at the day's last step, emulator vs CICE",
      {f"part {k}": (end_parts[:, k], true_parts[:, k]) for k in range(end_parts.shape[1])})

# the cells that ran away in the free runs (mirror pairs across the fold: i <-> 359 - i)
print("\nthe runaway cells, day 1 (2005-02-01): change over the day emulator / ACCESS-OM2 (z); parts 4,5 emulator / CICE")
index = {int(cid): q for q, cid in enumerate(grid.ocean_cells)}
for j, i in [(298, 338), (298, 339), (298, 20), (298, 21), (299, 22), (299, 23), (299, 336), (299, 337)]:
    q = index.get(j * W + i)
    if q is None:
        print(f"({j},{i}) land"); continue
    o = " ".join(f"{n} {float(end_oc[0, v, q] - start_oc[0, v, q]):+.3f}/{float(true_oc[0, v, q] - start_oc[0, v, q]):+.3f}"
                 for v, n in enumerate(names) if n in ("SST", "u", "v", "heat"))
    p = " ".join(f"p{k} {float(end_parts[0, k, q]):+.3g}/{float(true_parts[0, k, q]):+.3g}" for k in (4, 5))
    print(f"({j},{i}) {o} | {p}")

print("\nWITH CICE'S ICE-OCEAN STRESS PRESCRIBED: the runaway cells' change over the day, emulator ice stress / CICE stress / ACCESS-OM2 (z)")
for j, i in [(298, 338), (298, 339), (299, 22), (299, 23), (299, 336), (299, 337)]:
    q = index.get(j * W + i)
    print(f"({j},{i}) " + " ".join(f"{n} {float(end_oc[0, v, q] - start_oc[0, v, q]):+.3f} / {float(end_oc_p[0, v, q] - start_oc[0, v, q]):+.3f}"
                                   f" / {float(true_oc[0, v, q] - start_oc[0, v, q]):+.3f}" for v, n in enumerate(names) if n in ("u", "v")))
table("OCEAN with CICE's stress prescribed: change over the day (z), emulator vs ACCESS-OM2",
      {n: (end_oc_p[:, v] - start_oc[:, v], true_oc[:, v] - start_oc[:, v]) for v, n in enumerate(names) if n in ("u", "v")})

# are the worst cells all at the fold? the 25 cells with the largest one-day u / v error (CICE stress prescribed),
# mean over the 8 days, anywhere on the globe
for v, n in ((4, "u"), (5, "v")):
    err = ((end_oc_p[:, v] - start_oc[:, v]) - (true_oc[:, v] - start_oc[:, v])).abs().mean(0)
    top = torch.argsort(err.nan_to_num(0), descending=True)[:25].cpu().numpy()
    print(f"\nworst {n} cells (mean |error| z over 8 days, CICE stress prescribed): " +
          " ".join(f"({jj[q]},{ii[q]}) {float(err[q]):.2f}" for q in top))
    for name, m in regions.items():
        print(f"   {name}: mean |err| {float(err[m].mean()):.3f}, 99th pct {float(err[m].quantile(0.99)):.3f}")

# a systematic push (same sign on all 8 days, through the seasons) against a random error: per cell, mean signed
# error / mean |error| (1: always the same sign); the cells most consistently pushed, among those with mean |err| > 0.3
for v, n in ((4, "u"), (5, "v")):
    e = (end_oc_p[:, v] - start_oc[:, v]) - (true_oc[:, v] - start_oc[:, v])
    bias, mag = e.mean(0), e.abs().mean(0)
    cons = (bias / (mag + 1e-9)).nan_to_num(0)
    score = (cons.abs() * (mag > 0.3)).nan_to_num(0)
    top = torch.argsort(score, descending=True)[:20].cpu().numpy()
    print(f"\nmost consistent {n} push (consistency, mean signed error z): " +
          " ".join(f"({jj[q]},{ii[q]}) {float(cons[q]):+.2f} {float(bias[q]):+.2f}" for q in top))
    for name, m in regions.items():
        print(f"   {name}: cells with consistency > 0.9 and mean |err| > 0.3: {int(((cons.abs() > 0.9) & (mag > 0.3) & m).sum())} of {int(m.sum())}")
