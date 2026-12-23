"""
Sea-ice emulator pilot: CICE5's step (5400 s) emulated alone, driven by ACCESS-OM2's own ocean (what CICE received)
and the JRA55-do atmosphere, trained on 1970, validated on 1971. To find the wrinkles before the joint MOM5+CICE
emulator.

State (18, per cell, physical): aicen (5 categories, fraction), vicen (5, m), vsnon (5, m), Tsfc (degC), u, v (m/s).
One step, from the state at the end of step k-1 to the end of step k (ingest.py's conventions):
    Y   = relu(X + thermo + ridge)                   cell-local: thermodynamics (any sign) and the redistribution
                                                     between categories that ridging makes (volume and snow: summing
                                                     to 0 over categories; area: free, ridging closes area)
    X'  = Y + convergence of face transports         advection by the ice drift: what leaves a cell enters its
                                                     neighbour (FaceTransport); never more out of a cell than it holds
                                                     (FaceTransport.limit, room_down = Y)
    aicen scaled down so their sum is at most 1
    Tsfc, u, v: the latest plus the network's change
    to the ocean: fsalt = -rho_i S_ice / 1000 x (thermodynamic ice volume change) / dt, exactly as CICE (budget.py:
    slope -4.585, S_ice 5 psu); fresh, fhocn, fswthru, strocn x/y: predicted
Loss: on daily means (16 steps), as the ocean emulator: the state, the to-ocean fluxes, and the day's thermodynamic and
dynamic volume and area changes (CICE's dvidtt, dvidtd, daidtt, daidtd), all in units of their std, area-weighted.
Curriculum: 1-day rollouts, then 2, then 4 days.

    srun ... python -u pilot.py            (one process per GCD)
"""
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import sys
sys.path.insert(0, os.environ.get("OM2_SRC", "/software/projects/pawsey0364/txs156/OM2-emulator/src"))
from Emulator.om2_model_utils import UNet                      # noqa: E402
from Experiment.native import FaceTransport                     # noqa: E402

ROOT = Path(os.environ.get("OM2_ROOT", "/scratch/pawsey0364/txs156/OM2-emulator"))
ICE = Path(os.environ.get("ICE_DATA", ROOT / "ice"))
OUT = ROOT / "ice" / os.environ.get("ICE_RUN", "pilot")
TRAIN_YEAR, VALID_YEAR = 1970, 1971
DT = 5400.0
SPD = 16
FSALT_PER_GROWTH = -917.0 * 5.0 / 1000.0          # kg salt / m2 per m of ice grown (CICE: rho_i 917, ice_ref_salinity 5)
NC = 5
WIDTH = 4
LR = 3e-4
BATCH = 2                                            # per GCD
CURRICULUM = [(1, 1500), (2, 1500), (4, 1500)]      # (days per rollout, iterations)
VALID_EVERY = 500
SMOKE = os.environ.get("ICE_SMOKE") == "1"
if SMOKE:
    CURRICULUM = [(1, 20), (2, 10)]
    VALID_EVERY = 15

# channels of the state
A, V, S = slice(0, 5), slice(5, 10), slice(10, 15)
EXT = slice(0, 15)
TSFC, U, VV = 15, 16, 17
N_STATE = 18
N_ATM, N_OCN = 9, 7                                  # atmosphere; ocean: sst, sss, uocn, vocn, frzmlt, slope x, y
N_FLUX = 6                                           # fresh, fsalt, fhocn, fswthru, strocnx, strocny
PRED_FLUX = [0, 2, 3, 4, 5]                          # predicted (fsalt is imposed)
OUTPUTS = 15 + 15 + 15 + 15 + 3 + len(PRED_FLUX)    # east, north faces; thermo; ridge; Tsfc,u,v; fluxes
VECTOR_INPUTS = [U, VV, N_STATE + U, N_STATE + VV, 2 * N_STATE + 2, 2 * N_STATE + 3,
                 2 * N_STATE + N_ATM + 2, 2 * N_STATE + N_ATM + 3, 2 * N_STATE + N_ATM + 5, 2 * N_STATE + N_ATM + 6]
N_IN = 2 * N_STATE + N_ATM + N_OCN + 3               # + sin, cos day of year, sin latitude
# outputs that are grid components of vectors (odd across the fold): the east and north face transports, u, v, and the
# ocean stress strocnx, strocny among the fluxes
VECTOR_OUTPUTS = list(range(30)) + [61, 62] + [63 + PRED_FLUX.index(4), 63 + PRED_FLUX.index(5)]
# vector channels are normalised about 0, not their mean: the fold padding flips the sign of the z-score, which is the
# far side's z-score only if the mean is 0 (with the mean, ocean u's ghost rows were 0.30 z off, uas 0.24 z)
VECTOR_STATE, VECTOR_ATM, VECTOR_OCEAN = [U, VV], [2, 3], [2, 3, 5, 6]


def log(*a):
    if RANK == 0:
        print(time.strftime("%H:%M:%S"), *a, flush=True)


class Year:
    def __init__(self, year, device, root=None):
        root = Path(root or ICE)
        d = torch.load(root / f"ice_year_{year}.pt", weights_only=False, mmap=True)
        self.state, self.tend, self.to_ocean = d["state"], d["tend"], d["to_ocean"]
        self.from_ocean, self.slope = d["from_ocean"], d["slope"]      # concatenated per window, not here: a
                                                                      # full-year copy was 11 GB per process
        self.atm = torch.load(root / f"atm_{year}.pt", weights_only=False, mmap=True)["records"]
        self.cells, self.area = d["cells"], d["area"]
        self.n = self.state.shape[0]
        self.year = year

    def window(self, k0, steps, device):
        """records k0-2 .. k0+steps-1 of the state (the two before the first step), and the step inputs/targets of
        k0 .. k0+steps-1"""
        g = lambda x, a, b: x[a:b].to(device, non_blocking=True).float()
        return {"state": g(self.state, k0 - 2, k0 + steps), "tend": g(self.tend, k0, k0 + steps),
                "to_ocean": g(self.to_ocean, k0, k0 + steps), "ocean": torch.cat([g(self.from_ocean, k0, k0 + steps), g(self.slope, k0, k0 + steps)], 1),
                "atm": self.atm[torch.arange(k0, k0 + steps) // 2].to(device).float(),
                "k": torch.arange(k0, k0 + steps)}


def stats(year):
    """means and stds from every 7th step of the training year (fixed thereafter)"""
    idx = torch.arange(2, year.n, 7)
    st = year.state[idx].double()
    d = (year.state[idx] - year.state[idx - 1]).double()
    rms = lambda x: x.pow(2).mean((0, 2)).sqrt()
    out = {"state_mean": st.mean((0, 2)), "state_std": st.std((0, 2)).clamp_min(1e-6),
           "tend_std": rms(d).clamp_min(1e-9),
           "split_std": rms(year.tend[idx].double()).clamp_min(1e-12),
           "flux_std": rms(year.to_ocean[idx].double()).clamp_min(1e-9)}
    oc = torch.cat([year.from_ocean[idx], year.slope[idx]], 1).double()
    out["ocean_mean"], out["ocean_std"] = oc.mean((0, 2)), oc.std((0, 2)).clamp_min(1e-9)
    at = year.atm[idx // 2].double()
    out["atm_mean"], out["atm_std"] = at.mean((0, 2)), at.std((0, 2)).clamp_min(1e-9)
    # per-category (a, v, s) tendency scales pooled over categories, so a rare thick category is not over-scaled
    for sl in (A, V, S):
        out["tend_std"][sl] = out["tend_std"][sl].pow(2).mean().sqrt()
        out["state_std"][sl] = out["state_std"][sl].pow(2).mean().sqrt()
        out["state_mean"][sl] = 0.0
    return {k: v.float() for k, v in out.items()}


class IceStep(nn.Module):
    def __init__(self, mask, cells, area, lat, st):
        super().__init__()
        self.unet = UNet(input_channel_count=N_IN, output_channel_count=OUTPUTS, width_multiplier=WIDTH,
                         width_channel_count=16, vector_inputs=VECTOR_INPUTS, vector_outputs=VECTOR_OUTPUTS)
        with torch.no_grad():
            self.unet.dec3.conv.weight.zero_()
            self.unet.dec3.conv.bias.zero_()
        self.faces = FaceTransport(mask)
        self.register_buffer("mask", torch.as_tensor(mask).float())
        self.register_buffer("cells", cells)
        self.register_buffer("area", area.double())
        self.register_buffer("sinlat", torch.sin(torch.deg2rad(lat)).float())
        for k, v in st.items():
            self.register_buffer(k, v)
        for k, idx in (("state", VECTOR_STATE), ("atm", VECTOR_ATM), ("ocean", VECTOR_OCEAN)):
            keep = torch.ones_like(st[f"{k}_mean"])
            keep[idx] = 0.0
            self.register_buffer(f"{k}_mean_keep", keep, persistent=False)     # in the forward, so old stats files work
        self.H, self.W = mask.shape

    def to_grid(self, x):
        out = x.new_zeros(*x.shape[:-1], self.H * self.W)
        out[..., self.cells] = x
        return out.view(*x.shape[:-1], self.H, self.W)

    def at_ocean(self, x):
        return x.flatten(-2)[..., self.cells]

    def forward(self, prev, cur, atm, ocean, k):
        """prev, cur (B, 18, N) physical states at the end of steps k-2, k-1; atm (B, 9, N); ocean (B, 7, N); k (B,)
        -> new state (B, 18, N), to-ocean fluxes (B, 6, N), split (B, 4, N): thermo volume, dynamic volume, thermo
        area, dynamic area changes of the step (sum over categories)"""
        B, _, N = cur.shape
        z = lambda x, m, s: (x - m[None, :, None]) / s[None, :, None]
        doy = 2 * math.pi * (k.to(cur.device).float() % (365 * SPD)) / (365 * SPD)
        const = torch.stack([torch.sin(doy)[:, None].expand(B, N), torch.cos(doy)[:, None].expand(B, N),
                             self.sinlat[None].expand(B, N)], 1)
        sm, am, om = (self.state_mean * self.state_mean_keep, self.atm_mean * self.atm_mean_keep,
                      self.ocean_mean * self.ocean_mean_keep)
        x = torch.cat([z(prev, sm, self.state_std), z(cur, sm, self.state_std),
                       z(atm, am, self.atm_std), z(ocean, om, self.ocean_std), const], 1)
        out = self.unet(self.to_grid(x.float()).contiguous(memory_format=torch.channels_last),
                        self.mask[None, None].expand(B, 1, -1, -1)).float()
        o = self.at_ocean(out)                                            # (B, OUTPUTS, N)
        ts = self.tend_std[None, :, None]
        east, north = out[:, 0:15], out[:, 15:30]
        thermo = o[:, 30:45] * ts[:, EXT]
        ridge = o[:, 45:60] * ts[:, EXT]
        ridge = torch.cat([ridge[:, A], ridge[:, V] - ridge[:, V].mean(1, keepdim=True),
                           ridge[:, S] - ridge[:, S].mean(1, keepdim=True)], 1)   # volume, snow: zero-sum over categories
        ext = cur[:, EXT].double()
        thermo = torch.maximum(thermo.double(), -(ext + ridge.double()))   # cannot melt more than is there
        y = (ext + thermo + ridge.double()).clamp_min(0)
        area = self.area[None, None]
        scale = self.to_grid((self.tend_std[EXT].double()[None, :, None] * area).expand(B, 15, N))
        oe, on, of = self.faces.transports(east, north, scale)
        big = torch.full_like(scale, 1e30)
        oe, on, of, _ = self.faces.limit(oe, on, of, big, self.to_grid(y * area))
        conv = self.at_ocean(self.faces.converge(oe, on, of)) / area
        ext_new = (y + conv).clamp_min(0)
        total = ext_new[:, A].sum(1, keepdim=True)
        ext_new = torch.cat([ext_new[:, A] / total.clamp_min(1.0), ext_new[:, 5:]], 1)
        rest = cur[:, 15:] + o[:, 60:63] * ts[:, 15:]
        new = torch.cat([ext_new.float(), rest], 1)
        thermo_v = thermo[:, V].sum(1)
        flux = torch.zeros(B, N_FLUX, N, device=cur.device)
        flux[:, PRED_FLUX] = o[:, 63:] * self.flux_std[PRED_FLUX][None, :, None]
        flux[:, 1] = (FSALT_PER_GROWTH * thermo_v / DT).float()
        dyn = ext_new.double() - ext - thermo
        split = torch.stack([thermo_v, dyn[:, V].sum(1), thermo[:, A].sum(1), dyn[:, A].sum(1)], 1).float()
        return new, flux, split


def rollout(model, w, b0, with_grad=True):
    """w: a batch of windows (dict of (B, T, ...)) -> per-step states, fluxes, splits (B, T, ...)"""
    prev, cur = w["state"][:, 0], w["state"][:, 1]
    T = w["tend"].shape[1]
    outs = []
    for t in range(T):
        args = (prev, cur, w["atm"][:, t], w["ocean"][:, t], w["k"][:, t])
        if with_grad:
            new, flux, split = checkpoint(model, *args, use_reentrant=False)
        else:
            new, flux, split = model(*args)
        outs.append((new, flux, split))
        prev, cur = cur, new
    return [torch.stack(x, 1) for x in zip(*outs)]


def daily(x):
    B, T = x.shape[:2]
    return x.view(B, T // SPD, SPD, *x.shape[2:]).mean(2)


def loss_terms(model, w, pred):
    st, fl, sp = pred
    wa = (model.area / model.area.sum()).float()[None, None, None]
    err = lambda p, t, s: (((daily(p) - daily(t)) / s[None, None, :, None]).pow(2) * wa).sum(-1).mean((0, 1))
    e_state = err(st, w["state"][:, 2:], model.state_std)
    e_flux = err(fl, w["to_ocean"], model.flux_std)
    e_split = err(sp, w["tend"], model.split_std)
    return e_state, e_flux, e_split


def batch_windows(year, days, B, device, gen):
    steps = days * SPD
    k0 = torch.randint(2, year.n - steps, (B,), generator=gen)
    ws = [year.window(int(k), steps, device) for k in k0]
    return {k: torch.stack([w[k] for w in ws]).to(device) for k in ws[0]}


@torch.no_grad()
def validate(model, year, device, starts=tuple(range(20, 360, 43)), days=10):
    """10-day rollouts from 8 starts through the validation year, shared out over the ranks (each its own starts, in
    parallel): daily rms error (units of std) of total ice area, total ice volume, snow, averaged over the starts"""
    rank, world = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
    res = [torch.zeros(days, 3, device=device)]
    for w in year:                                  # this rank's windows (validation_windows)
        st, fl, sp = rollout(model, w, 0, with_grad=False)
        p, t = daily(st)[0], daily(w["state"][:, 2:])[0]
        wa = (model.area / model.area.sum()).float()
        r = lambda x, y, s: (((x - y) / s).pow(2) * wa).sum(-1).sqrt()
        res.append(torch.stack([r(p[:, A].sum(1), t[:, A].sum(1), model.state_std[0] * 5 ** 0.5),
                                r(p[:, V].sum(1), t[:, V].sum(1), model.state_std[5] * 5 ** 0.5),
                                r(p[:, S].sum(1), t[:, S].sum(1), model.state_std[10] * 5 ** 0.5)], 1))   # (days, 3)
    res = torch.stack(res).sum(0)
    if world > 1:
        dist.all_reduce(res)
    return res / len(starts)


def validation_windows(year, device, starts=tuple(range(20, 360, 43)), days=10):
    """this rank's share of the validation starts, read once into memory (CPU), so the validation year is not kept
    mapped by every rank"""
    rank, world = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
    out = []
    for d0 in starts[rank::world]:
        w = year.window(d0 * SPD + 2, days * SPD, "cpu")
        out.append({k: v.clone()[None] for k, v in w.items()})
    return out


def batch_windows_at(year, k0, days, device):
    w = year.window(k0, days * SPD, device)
    return {k: v[None] for k, v in w.items()}


@torch.no_grad()
def free_run(model, year, device, days=365):
    """the ice alone for a year, driven by ACCESS-OM2's ocean and the atmosphere: daily hemispheric area and volume,
    emulator vs CICE"""
    lat = model.sinlat
    north, south = lat > 0, lat < 0
    a = model.area.float()
    w0 = year.window(2, 1, device)
    prev, cur = w0["state"][0], w0["state"][1]
    out = []
    k = 2
    for d in range(days):
        if k + SPD > year.n:
            break
        w = year.window(k, SPD, device)
        acc = []
        for t in range(SPD):
            prev, (cur, _, _) = cur, model(prev[None], cur[None], w["atm"][t][None], w["ocean"][t][None], w["k"][t:t + 1])
            cur = cur[0]
            ta = w["state"][2 + t]
            acc.append(torch.stack([(x[A].sum(0) * a * m).sum() for x in (cur, ta) for m in (north, south)]
                                   + [(x[V].sum(0) * a * m).sum() for x in (cur, ta) for m in (north, south)]))
        out.append(torch.stack(acc).mean(0))
        k += SPD
        if not torch.isfinite(cur).all():
            log(f"free run non-finite on day {d}")
            break
    return torch.stack(out).cpu()   # (days, 8): area N, S (emu), area N, S (cice), volume N, S (emu), N, S (cice)


def main():
    global RANK
    RANK = int(os.environ.get("SLURM_PROCID", 0))
    world = int(os.environ.get("SLURM_NTASKS", 1))
    local = int(os.environ.get("SLURM_LOCALID", 0))
    os.environ.setdefault("MASTER_PORT", "29517")
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl", rank=RANK, world_size=world, timeout=__import__("datetime").timedelta(hours=2))
    OUT.mkdir(parents=True, exist_ok=True)
    train = Year(TRAIN_YEAR, device)                                  # ICE_DATA: node shared memory (run.slurm)
    valid_year = Year(VALID_YEAR, device, root=ROOT / "ice")          # in place on /scratch, mapped only briefly
    valid = [{k: v.to(device) for k, v in w.items()} for w in validation_windows(valid_year, device)]
    del valid_year
    import xarray as xr
    m = xr.open_dataset(ROOT / "data" / "1deg_ocean_heat_emulator_data_v5.nc")
    mask = np.isfinite(m["total_surface_heat_flx"].isel(time=0).values)
    lat2 = np.broadcast_to(m["yt_ocean"].values[:, None], mask.shape).ravel()[train.cells.numpy()]
    st = torch.load(ICE / "stats_1970.pt")                  # stats.py, on CPU beforehand
    model = IceStep(mask, train.cells, train.area, torch.as_tensor(lat2).float(), st).to(device)
    model.unet = model.unet.to(memory_format=torch.channels_last)
    if world > 1:                                   # same initial weights everywhere; gradients averaged by hand
        for p_ in model.unet.parameters():
            dist.broadcast(p_.data, 0)
    opt = torch.optim.AdamW(model.unet.parameters(), lr=LR, weight_decay=0.0)
    total_iters = sum(n for _, n in CURRICULUM)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=total_iters, pct_start=0.05)
    gen = torch.Generator().manual_seed(1234 + RANK)
    it, t0 = 0, time.time()
    start_it = 0
    resume = os.environ.get("ICE_RESUME")
    if resume:                                        # weights (and optimizer, schedule if saved) from a checkpoint
        ck = torch.load(resume, map_location=device, weights_only=False)
        model.unet.load_state_dict(ck["unet"])
        start_it = ck["it"]
        if "opt" in ck:
            opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        else:
            for _ in range(start_it):
                sched.step()
        log(f"resumed from {resume} at iteration {start_it} ({'with' if 'opt' in ck else 'without'} optimizer state)")
        gen.manual_seed(4321 + RANK)
    log(f"world {world}, inputs {N_IN}, outputs {OUTPUTS}, params {sum(p.numel() for p in model.unet.parameters()) / 1e6:.2f} M")
    for days, n in CURRICULUM:
        for _ in range(n):
            if it < start_it:
                it += 1
                continue
            w = batch_windows(train, days, BATCH, device, gen)
            pred = rollout(model, w, 0)
            e_state, e_flux, e_split = loss_terms(model, w, pred)
            loss = e_state.mean() + 0.5 * e_flux[PRED_FLUX].mean() + 0.5 * e_split.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if world > 1:
                for name_, p_ in model.unet.named_parameters():
                    if p_.grad is None:
                        if it == 0:
                            log(f"no gradient: {name_}")
                        p_.grad = torch.zeros_like(p_)
                grads = [p_.grad for p_ in model.unet.parameters()]
                flat = torch.cat([g.flatten() for g in grads])
                dist.all_reduce(flat)
                flat /= world
                o_ = 0
                for g in grads:
                    g.copy_(flat[o_:o_ + g.numel()].view_as(g)); o_ += g.numel()
            gn = torch.nn.utils.clip_grad_norm_(model.unet.parameters(), 1.0)
            opt.step()
            sched.step()
            it += 1
            if it % 50 == 0 or SMOKE:
                log(f"it {it} days {days} loss {loss.item():.4f} state {e_state.mean().item():.4f} "
                    f"[a {e_state[A].mean().item():.3f} v {e_state[V].mean().item():.3f} s {e_state[S].mean().item():.3f} "
                    f"T {e_state[TSFC].item():.3f} uv {e_state[16:].mean().item():.3f}] flux {e_flux[PRED_FLUX].mean().item():.4f} "
                    f"split {e_split.mean().item():.4f} fsalt {e_flux[1].item():.4f} gn {gn.item():.2f} "
                    f"{(time.time() - t0) / max(it - start_it, 1):.2f} s/it")
            if it % VALID_EVERY == 0:
                v = validate(model, valid, device)
                log(f"VALID it {it}: rms (std units) total area d1 {v[0, 0]:.3f} d5 {v[4, 0]:.3f} d10 {v[9, 0]:.3f}; "
                    f"volume d1 {v[0, 1]:.3f} d5 {v[4, 1]:.3f} d10 {v[9, 1]:.3f}; snow d10 {v[9, 2]:.3f}")
                if RANK == 0:
                    torch.save({"unet": model.unet.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                                "it": it}, OUT / "checkpoint.pt")
    if RANK == 0:
        torch.save({"unet": model.unet.state_dict(), "it": it}, OUT / "checkpoint.pt")
        fr = free_run(model, Year(VALID_YEAR, device, root=ROOT / "ice"), device, days=20 if SMOKE else 365)
        torch.save(fr, OUT / "free_run_1971.pt")
        for d in [0, 29, 89, 179, 269, len(fr) - 1]:
            if d < len(fr):
                f = fr[d] / 1e12
                log(f"FREE day {d + 1}: area N {f[0]:.2f}/{f[2]:.2f} S {f[1]:.2f}/{f[3]:.2f} M km2; "
                    f"volume N {f[4]:.2f}/{f[6]:.2f} S {f[5]:.2f}/{f[7]:.2f} 10^3 km3 (emulator/CICE)")
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
