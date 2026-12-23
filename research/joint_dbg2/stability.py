"""Quick stability test (minutes, instead of a 5-year free run): does the emulator damp or grow a perturbation?

From ACCESS-OM2's state on STARTS (validation year 2004), STAB_DAYS days of the free-running emulator (B = 1, the
free runs' compiled graph), three runs each with the same noise realisation:
  ref      unperturbed
  checker  + a 2-grid-point checkerboard in the starting surface u, v (fast.checker_anomaly, rms CHK_MS m/s in the open
           ocean, x 3 within 2 cells of land): the free runs' growing grid-scale mode
  column   + a smooth column heat and salt anomaly (fast.column_anomaly, COL_Z z-scores x (1 - tie fit)^2): the drift
The perturbation fields are the same for every model (seeded by the start). Daily, from the daily means:
  checker: the checkerboard of (checker - ref) u, v over 2x2 ocean blocks, open ocean and coast, / its value at the start
           (< 1 damped, > 1 grown); and the ref run's own checkerboard (m/s: its growth unperturbed; ACCESS-OM2 ~0.002)
  column:  the fraction of the starting heat anomaly still there (<column - ref, a0> / <a0, a0>, area-weighted), and
           the SST response under the warm anomaly (mean column - ref SST where a0 is in its top quarter, K: a warm
           column should not cool the surface; joint_nomem cooled it)
Run:  ./step.sh HOLDER stab RUN   (2 ranks on one node, the starts split between them) -> RUN/stability.pt, a table.
"""
import os
import time

import numpy as np
import torch

import fast
import full
from full import T, nat, npl

STARTS = ["2004-02-01", "2004-05-01", "2004-08-01", "2004-11-01"]
STARTS16 = [f"2004-{m:02d}-{d:02d}" for m in range(1, 13) for d in (5,)] + ["2004-02-20", "2004-05-20", "2004-08-20",
                                                                          "2004-11-20"]   # on 8+ GPUs (worker.py)
STAB_DAYS = int(os.environ.get("STAB_DAYS", "30"))
CHK_MS, COL_Z = 0.05, 5.0
REPORT = [1, 2, 5, 10, 20, 30, 45, 60]


def blocks(x, sign, wet):
    """(2, H, W) -> the checkerboard's block values (2, H-1, W-1), zero off wet blocks"""
    s = x * sign
    return (s[:, :-1, :-1] + s[:, 1:, :-1] + s[:, :-1, 1:] + s[:, 1:, 1:]) / 4 * wet


def run(joint, data, loader, device, day, pert, seed):
    c = joint.step.coupler
    days = torch.tensor([day])                                     # on the CPU, as full.free_run's
    memory = data.true_start(days, c.to_grid)
    l2, frazil, parts = data.ice_start(days, device)
    ice_prev, ice_cur = l2[:, :18], l2[:, 18:]
    _, std0 = c.normalisation.state(days.to(device) * nat.STEPS_PER_DAY - 1)
    last2 = memory.last2.clone()
    if "dv" in pert:
        dv = c.to_grid(c.at_ocean(pert["dv"]).double() / std0[:, 4:6].double())
        last2[:, [4, 5]] += dv.to(last2.dtype); last2[:, [10, 11]] += dv.to(last2.dtype)
    if "dh" in pert:
        dz = c.to_grid((pert["dh"] / std0[:, :2].double()).float())
        last2[:, [0, 1]] += dz.to(last2.dtype); last2[:, [6, 7]] += dz.to(last2.dtype)
    memory = nat.NativeMemory(last2, memory.ring, memory.day_sum, memory.phase)
    torch.manual_seed(seed)
    out = []
    loader.request(days)
    for i in range(STAB_DAYS):
        di = loader.get()
        if i + 1 < STAB_DAYS:
            loader.request(days + i + 1)
        blocks_ = memory.ring.unflatten(1, (2, nat.MEMORY_BLOCK_DAYS)).mean(2)
        acc = 0.0
        for k in range(nat.STEPS_PER_DAY):
            inputs = npl.step_inputs(di, k)
            carry = joint.carry if (k > 0 or i > 0) else None
            with torch.autocast("cuda", dtype=torch.float16):
                pred, ice_new, parts, _, frazil = joint(memory.last2, blocks_, ice_prev, ice_cur, parts, frazil, inputs,
                                                        carry)
            pred = pred.float()
            acc = acc + c.physical(c.at_ocean(pred).double(), inputs["steps"])
            memory = memory.advance(pred, inputs["steps"], c)
            ice_prev, ice_cur = ice_cur, ice_new
        out.append((acc / nat.STEPS_PER_DAY)[0].float())          # (6, N) physical daily mean
    return torch.stack(out)                                          # (D, 6, N)


def main():
    ctx = full.context()
    rank, world, device = ctx["rank"], ctx["world"], ctx["device"]
    grid, normalisation, step, ice, joint, *_ = ctx["built"]
    RUN = full.RUN
    starts = STARTS16 if world >= 8 else STARTS
    s = torch.load(RUN / "best.pt", map_location=device, weights_only=False)
    T.load_noisy(step.network.tendency_network, {k[len("tendency_network."):]: v for k, v in s["network"].items()})
    T.load_noisy(ice.unet, s["ice"])
    c = joint.step.coupler
    data, loader = full.cached(("stab", 2003, 2006), lambda: full.Data(range(2003, 2006), grid, normalisation, device),
                               lambda d: T.JointLoader(d, npl.GridTables(grid, device), device))
    H, W = c.mask.shape[-2:]
    g = c.to_grid(torch.ones(1, 1, len(c.cell_area), device=device))[0, 0] > 0
    wet = (g[:-1, :-1] & g[1:, :-1] & g[:-1, 1:] & g[1:, 1:]).float()
    coast = torch.nn.functional.max_pool2d((~g).float()[None, None], 5, stride=1, padding=2)[0, 0][:-1, :-1] > 0
    w_open, w_coast = wet * ~coast, wet * coast
    sign = 1.0 - 2.0 * ((torch.arange(H, device=device)[:, None] + torch.arange(W, device=device)[None]) % 2)
    rms = lambda b, w: float((b.pow(2) * w).sum() / (w.sum() * b.shape[0])) ** 0.5
    w_area = c.cell_area.double()
    saved = fast.CHK_AUG_P, fast.CHK_AUG_MS, fast.AUG_P, fast.AUG_SIGMA
    fast.CHK_AUG_P, fast.CHK_AUG_MS, fast.AUG_P, fast.AUG_SIGMA = 1.0, (CHK_MS, CHK_MS), 1.0, (COL_Z, COL_Z)
    if rank == 0:
        print(f"STAB evaluating {RUN / 'best.pt'} (epoch {s['epoch']}), {STAB_DAYS} days", flush=True)
    res = {}
    for j in range(rank, len(starts), world):
        day = full.day_of(starts[j])
        torch.manual_seed(1000 + j)
        dv = fast.checker_anomaly(joint, [day], 1, device).double()                       # (1, 2, H, W) m/s
        dh = fast.column_anomaly(joint, [day], 1, device)   # (1, 2, N) physical
        t0 = time.time()
        with torch.no_grad():
            ref = run(joint, data, loader, device, day, {}, 7 + j)
            chk = run(joint, data, loader, device, day, {"dv": dv}, 7 + j)
            col = run(joint, data, loader, device, day, {"dh": dh}, 7 + j)
        b0 = blocks(dv[0].float(), sign, wet)
        c0 = (rms(b0, w_open), rms(b0, w_coast))
        a0 = dh[0, 0]
        warm = a0 > torch.quantile(a0[a0 > 0], 0.5) if (a0 > 0).any() else a0 > 0
        r = {"chk_open": [], "chk_coast": [], "ref_open": [], "ref_coast": [], "col_left": [], "col_sst": []}
        for d in range(STAB_DAYS):
            bd = blocks(c.to_grid((chk[d, 4:6] - ref[d, 4:6])[None])[0], sign, wet)
            br = blocks(c.to_grid(ref[d, 4:6][None])[0], sign, wet)
            r["chk_open"].append(rms(bd, w_open) / c0[0]); r["chk_coast"].append(rms(bd, w_coast) / c0[1])
            r["ref_open"].append(rms(br, w_open)); r["ref_coast"].append(rms(br, w_coast))
            dhd = (col[d, 0] - ref[d, 0]).double()
            r["col_left"].append(float((dhd * a0 * w_area).sum() / (a0 * a0 * w_area).sum()))
            dsst = (col[d, 2] - ref[d, 2]).double()
            r["col_sst"].append(float((dsst * w_area * warm).sum() / (w_area * warm).sum()))
        res[starts[j]] = r
        print(f"STAB {starts[j]}: day {STAB_DAYS} checker x{r['chk_open'][-1]:.2f} open x{r['chk_coast'][-1]:.2f} coast; "
              f"ref checker {r['ref_open'][-1]:.4f}/{r['ref_coast'][-1]:.4f} m/s; column left {r['col_left'][-1]:.2f}, "
              f"SST under warm {r['col_sst'][-1]:+.3f} K ({time.time() - t0:.0f} s)", flush=True)
    fast.CHK_AUG_P, fast.CHK_AUG_MS, fast.AUG_P, fast.AUG_SIGMA = saved
    torch.save(res, RUN / f"stability_{rank}.pt")
    if rank == 0:
        for q in range(1, world):
            while not (RUN / f"stability_{q}.pt").exists():
                time.sleep(5)
        time.sleep(2)
        for q in range(1, world):
            res.update(torch.load(RUN / f"stability_{q}.pt", weights_only=False))
        torch.save(res, RUN / "stability.pt")
        keys = ["chk_open", "chk_coast", "ref_open", "ref_coast", "col_left", "col_sst"]
        print("STAB mean over starts: day | checker left open, coast | ref checker open, coast m/s | column left | "
              "SST under warm K", flush=True)
        for d in REPORT:
            if d <= STAB_DAYS:
                m = [np.mean([res[k][key][d - 1] for k in res]) for key in keys]
                print(f"STAB day {d:3d} | {m[0]:.3f} {m[1]:.3f} | {m[2]:.4f} {m[3]:.4f} | {m[4]:.3f} | {m[5]:+.4f}",
                      flush=True)
        for q in range(world):
            (RUN / f"stability_{q}.pt").unlink(missing_ok=True)
    if world > 1:
        torch.distributed.barrier()


if __name__ == "__main__":
    main()
