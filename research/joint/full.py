"""
The full joint MOM5+CICE run, on the simple UNet's split (src/Experiment/config.py TimeConfig):
    train 1970-2003, validate 2004 (40-day windows from ACCESS-OM2's state), test: one free run from ACCESS-OM2's
    state on 1 February 2005 to 30 November 2018; control: the May 1990 - April 1991 forcing repeated 10 times.
Training carries on from the joint pilot (research/joint/train.py, which saw 1970-1980 only) in its last stage: 40-day
windows, gradients through 10 random days. Early stopping as Keras / Lightning EarlyStopping: stop when the 2004
validation loss (ocean + ice, the training objective) has not improved for PATIENCE epochs (min_delta 0), at most
MAX_EPOCHS; the best epoch's weights are kept (RUN/best.pt) and are the ones evaluated.
A CRPS ensemble (train.py Noisy, MEMBERS, fair_crps): both networks get fresh noise inputs at every step and each
training / validation sample is rolled out as T.MEMBERS members, scored by the fair CRPS (ocean and ice); the pilot's
deterministic weights start it, the noise weights 0. The coupler is v3 (prep3.py: CICE's stress recipe, 0.9% of
MOM's tau replayed) and the networks have the fold zipper (Emulator.om2_model_utils.fold_parity).

    MODE=train srun ... python -u full.py      (4 nodes)
    MODE=eval  srun -n 2 ... python -u full.py (rank 0 the test free run, rank 1 the control)
"""
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch._inductor.config as inductor_config
inductor_config.triton.coalesce_tiling_analysis = False   # its sympy rounding fails on the coupled step ("Expected a number but got Add")

import train as T
from train import nat, npl, icep
import fast

ROOT = T.ROOT
RUN = ROOT / "native" / os.environ.get("JOINT_RUN", "joint_fold")
PILOT = ROOT / "native" / "joint_pilot" / "checkpoint.pt"
TRAIN_YEARS, VALID_YEAR = (1970, 2003), 2004
TEST = ("2005-02-01", "2018-11-30")
CONTROL, CONTROL_REPEATS = ("1990-05-01", "1991-04-30"), 10
WINDOW, GRAD_DAYS = 40, 10
RECOMPUTE = False                   # a gradient day's graph kept whole (fast.window), not recomputed step by step in its
                                    # backward: 1.72 against 2.19 s a gradient day (diag/fasttest.py, 2026-12-14)
BATCHES_PER_EPOCH = 8               # x GLOBAL_BATCH = 2048 samples an epoch, ~ the pilot's 1920
GLOBAL_BATCH = 256                  # samples an update over every GPU: 4 a GPU on 8 nodes (57.9 GiB of the GCD's 64 with
                                    # the fused step), 2 on 16 (36.1 GiB; an update 17 s against 34: time ~ batch,
                                    # so 16 nodes halve an epoch, 2026-12-14)
BATCH_PER_GPU = 0                   # 0: GLOBAL_BATCH / the number of GPUs
                                    # (8 ran out; measured 2026-12-13, MEMTEST)
MAX_EPOCHS, PATIENCE = 100, 5
LR_OCEAN = LR_ICE = 1e-4            # the pilot's, at its batch
WARMUP_UPDATES = 16                 # 2 epochs
SMOKE = os.environ.get("SMOKE") == "1"
STATE_EVERY = 30                               # free runs: their whole state saved every 30 days (FREE_FROM)
DIAG = os.environ.get("DIAG") == "1"            # free runs: each day's largest |z| per ocean field and where; the last
                                                # 20 days saved (RUN/diag_<label>.pt) when the run goes non-finite
MEMTEST = int(os.environ.get("MEMTEST", "0"))   # > 0: one full-length update at this batch per GPU, print the peak, stop
if MEMTEST:
    BATCH_PER_GPU, BATCHES_PER_EPOCH = MEMTEST, 2      # the second update: the time without compilation
    RUN = ROOT / "native" / f"joint_memtest_{MEMTEST}"
if SMOKE:
    WINDOW, GRAD_DAYS, BATCHES_PER_EPOCH, MAX_EPOCHS, PATIENCE = 3, 2, 2, 2, 5
    BATCH_PER_GPU = 1                                       # one node: GLOBAL_BATCH / 8 would not fit
    RUN = ROOT / "native" / "joint_full_smoke"
    TRAIN_YEARS, VALID_YEAR = (1970, 1980), 1981            # the years prepared before the full set
    TEST, CONTROL = ("1981-02-01", "1981-12-31"), ("1980-05-01", "1981-04-30")


def day_of(date):
    return int((np.datetime64(date) - np.datetime64(f"{nat.FIRST_YEAR}-01-01")).astype(int))


class Data(T.JointData):
    """train.JointData with ACCESS-OM2's daily-mean z held in float16 (35 years of it in float32 is 21 GB a GCD; in
    float16 the z-scores keep ~1e-3 of a standard deviation, against errors of ~0.07)"""

    def __init__(self, years, grid, normalisation, device):
        self.grid, self.normalisation, self.device = grid, normalisation, device
        def path(y):
            local = npl.TRAIN_CACHE / f"train_{y}.pt"
            return local if local.exists() else nat.NATIVE_CACHE / f"train_{y}.pt"
        years = sorted(years)
        self.years = {y: torch.load(path(y), weights_only=False, mmap=True) for y in years}
        self.first_day = nat.year_start_step(years[0]) // nat.STEPS_PER_DAY
        daily = []
        for y in years:
            x = self.years[y]["daily"]
            days = torch.arange(x.shape[0]) + nat.year_start_step(y) // nat.STEPS_PER_DAY
            for k in range(0, len(days), 64):
                mean, std = normalisation.state((days[k:k + 64] * nat.STEPS_PER_DAY + nat.STEPS_PER_DAY // 2 - 1).to(device))
                daily.append(((x[k:k + 64].to(device).double() - mean) / std).half())
        self.daily_z = torch.cat(daily)
        self.joint = {y: torch.load(T.ICE / f"joint3_{y}.pt", weights_only=False, mmap=True) for y in years}
        self.atm9 = {y: torch.load(T.ICE / f"atm_{y}.pt", weights_only=False, mmap=True)["records"] for y in years}

    def day_z(self, days):
        return self.daily_z[torch.as_tensor(days, device=self.device) - self.first_day].float()


class GpuData(Data):
    """The days one GPU trains (or validates) on, held in its own memory: windows starting in [lo, hi) read only
    these, so a training update reads nothing from disk. Each GPU takes a contiguous share of the start days; the
    update's gradient, averaged over all GPUs, still covers every year. (The per-day reads from the memory-mapped
    files, 8 GPUs to a node's one NVMe at ~3.3 GB/s, left the GPUs idle, 2026-12-13.) The few per-window reads
    (true_start, ice_start) stay on the files."""

    KEYS = ("rest", "aice", "records", "atm9", "ice_truth", "records_before")

    def __init__(self, grid, normalisation, device, lo, hi, chunk=8):
        S = nat.STEPS_PER_DAY
        first = int(nat.step_year(np.array([(lo - nat.MEMORY_DAYS - 2) * S]))[0])
        last = int(nat.step_year(np.array([(hi + WINDOW) * S]))[0])
        super().__init__(range(max(first, nat.FIRST_YEAR), last + 1), grid, normalisation, device)
        self.lo, self.n = lo, hi + WINDOW - lo
        self.cache = None
        for k in range(0, self.n, chunk):
            days = torch.arange(lo + k, lo + min(k + chunk, self.n))
            host = T.JointData.day_host(self, days)
            if self.cache is None:
                self.cache = {key: torch.empty((self.n,) + tuple(host[key].shape[1:]), dtype=host[key].dtype,
                                               device=device) for key in self.KEYS}
            for key in self.KEYS:
                self.cache[key][k:k + len(days)].copy_(host[key], non_blocking=True)
        torch.cuda.synchronize(device)

    def gigabytes(self):
        return sum(v.numel() * v.element_size() for v in self.cache.values()) / 1e9


class GpuLoader(T.JointLoader):
    """JointLoader's interface on GpuData: a day's inputs are slices of the GPU-resident days"""

    def request(self, days):
        self.pending = torch.as_tensor(days)

    def get(self):
        days, self.pending = self.pending.to(self.device), None
        i = days - self.data.lo
        out = {k: v[i] for k, v in self.data.cache.items()}
        out["days"] = days
        return self.finish(out)


def build(device):
    grid, normalisation, coupler, _, losses, mask, area = npl.build(device)
    from Emulator.om2_loss_functions import field_loss
    # the field term: the fair CRPS of the members (MSE for a single member); the spectral term per member
    losses = [(1.0, lambda **k: field_loss(method="crps" if k.get("n_members", 1) > 1 else "mse", **k)), losses[1]]
    network = nat.native_network(npl.WIDTH_MULTIPLIER)
    network.tendency_network = T.Noisy(T.ocean_unet()).to(memory_format=torch.channels_last)   # the CRPS ensemble
    network.tendency_network.compile()
    step = T.JointStep(network, coupler).to(device)
    lat = torch.from_numpy(np.broadcast_to(grid.latitude[:, None], grid.mask.shape).ravel()[grid.ocean_cells].copy()).float()
    ice = icep.IceStep(grid.mask, torch.from_numpy(grid.ocean_cells).long(), torch.from_numpy(grid.area).float(), lat,
                       torch.load(ROOT / "ice" / "stats_1970.pt")).to(device)
    ice.unet = T.Noisy(T.ice_unet()).to(device=device, memory_format=torch.channels_last)
    # the ice UNet compiled, as the ocean UNet is: torch.compile fuses the padding/masking copies around every partial
    # convolution (2.5x a step for the ocean UNet, commit 7c9fe44). (The whole coupled step compiled failed in backward,
    # an in-place change to a saved (B, 2, W) tensor under the gradient days' recompute, 2026-12-14.)
    ice.unet.compile(dynamic=False)
    # the whole coupled step compiled as one function (fast.FastJoint): 0.65 against 1.16 s a day without gradient,
    # 2.19 against 4.15 s with (diag/fasttest.py, 2026-12-14)
    joint = fast.FastJoint(T.Joint(step, ice, grid, device).to(device))
    return grid, normalisation, step, ice, joint, losses, mask, area


def train_main():
    rank, world, device = npl.setup()
    global BATCH_PER_GPU
    BATCH_PER_GPU = BATCH_PER_GPU or GLOBAL_BATCH // world
    RUN.mkdir(parents=True, exist_ok=True)
    grid, normalisation, step, ice, joint, losses, mask, area = build(device)
    opt = torch.optim.Adam([{"params": step.network.parameters(), "lr": LR_OCEAN},
                            {"params": ice.unet.parameters(), "lr": LR_ICE}])
    scaler = torch.amp.GradScaler("cuda")
    ckpt = RUN / "checkpoint.pt"
    epoch0, updates, best, since = 0, 0, float("inf"), 0
    if ckpt.exists():
        s = torch.load(ckpt, map_location=device, weights_only=False)
        T.load_noisy(step.network.tendency_network, {k[len("tendency_network."):]: v for k, v in s["network"].items()}); T.load_noisy(ice.unet, s["ice"])
        opt.load_state_dict(s["optimizer"]); scaler.load_state_dict(s["scaler"])
        epoch0, updates, best, since = s["epoch"], s["updates"], s["best"], s["since"]
    else:
        s = torch.load(PILOT, map_location=device, weights_only=False)
        T.load_noisy(step.network.tendency_network, {k[len("tendency_network."):]: v for k, v in s["network"].items()}); T.load_noisy(ice.unet, s["ice"])
        # the pilot was trained without the fold constraint (Emulator.PartialConv2d, fold_gate): its trunk is a start,
        # but its output layers would map the now fold-consistent features wrongly, so both start at persistence
        with torch.no_grad():
            for net in (step.network.tendency_network.unet, ice.unet.unet):
                net.dec3.conv.weight.zero_()
                net.dec3.conv.bias.zero_()
    if since >= PATIENCE or epoch0 >= MAX_EPOCHS:
        if rank == 0:
            print(f"training already finished at epoch {epoch0}", flush=True)
            (RUN / "DONE").touch()
        return
    deadline = float(os.environ.get("DEADLINE", "inf"))      # the job's end (unix time): stop cleanly before it
    first_day = nat.year_start_step(TRAIN_YEARS[0]) // nat.STEPS_PER_DAY + nat.MEMORY_DAYS
    last_day = nat.year_start_step(TRAIN_YEARS[1] + 1) // nat.STEPS_PER_DAY        # windows end inside the training years
    v0 = nat.year_start_step(VALID_YEAR) // nat.STEPS_PER_DAY
    n_valid = max(world, 32)
    vstarts = v0 + 10 + torch.arange(n_valid) * ((366 - 10 - WINDOW) // n_valid)    # windows end inside VALID_YEAR
    # this GPU's share of the window starts, contiguous, and its validation windows: held in its memory
    shares = int(os.environ.get("SHARES", world))     # MEMTEST on one node: the share a GPU has in the full run
    edges = torch.linspace(first_day, last_day - WINDOW, shares + 1).round().long()
    lo, hi = int(edges[rank]), int(edges[rank + 1])
    t_load = time.time()
    data = GpuData(grid, normalisation, device, lo, hi)
    loader = GpuLoader(data, npl.GridTables(grid, device), device)
    mine_v = vstarts[rank::shares]
    vdata = GpuData(grid, normalisation, device, int(mine_v.min()), int(mine_v.max()) + 1)
    vloader = GpuLoader(vdata, npl.GridTables(grid, device), device)
    if rank == 0:
        print(f"days on the GPU: {hi - lo} starts, {data.gigabytes():.1f} + {vdata.gigabytes():.1f} GB, loaded in "
              f"{time.time() - t_load:.0f} s", flush=True)
    params = list(step.network.parameters()) + list(ice.unet.parameters())
    log = RUN / "epochs.csv"
    if rank == 0 and not log.exists():
        log.write_text("epoch,updates,train_ocean,train_ice,valid,valid_ocean,valid_ice,valid_ocean_d1,valid_ocean_d10,"
                       "valid_ocean_d40,valid_ice_d1,valid_ice_d10,valid_ice_d40,best,minutes\n")
    for epoch in range(epoch0, MAX_EPOCHS):
        gen = torch.Generator().manual_seed(7000 + rank + 1000 * epoch)
        t0, tr = time.time(), []
        for _ in range(BATCHES_PER_EPOCH):
            days = torch.randint(lo, hi, (BATCH_PER_GPU,), generator=gen)
            grad_days = set(torch.randperm(WINDOW, generator=gen)[:GRAD_DAYS].tolist())
            for g, base in zip(opt.param_groups, (LR_OCEAN, LR_ICE)):
                g["lr"] = base * min(1.0, (updates + 1) / WARMUP_UPDATES)
            opt.zero_grad(set_to_none=True)
            # each gradient day's backward at its end (fast.window): one day's graph held at a time
            loss, every = fast.window(joint, data, loader, days.repeat_interleave(T.MEMBERS), WINDOW, grad_days, losses,
                                      mask, area, device, T.MEMBERS, backward=lambda l: scaler.scale(l).backward(),
                                      recompute=RECOMPUTE)
            for p in params:
                if p.grad is None and p.requires_grad:
                    p.grad = torch.zeros_like(p)
            if world > 1:
                npl.allreduce_gradients(params, world)
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(params, T.CLIP_NORM)
            scaler.step(opt); scaler.update()
            updates += 1
            tr.append(every.mean(0))
            if rank == 0:
                print(f"epoch {epoch} update {updates} loss {loss.item():.4f} ocean {every[:, 0].mean():.4f} "
                      f"ice {every[:, 1].mean():.4f} gn {gn.item():.2f} {time.time() - t0:.0f} s", flush=True)
        tr = torch.stack(tr).mean(0)
        if rank == 0 and epoch == epoch0:
            print(f"GPU memory peak {torch.cuda.max_memory_allocated(device) / 2**30:.1f} GiB", flush=True)
        if MEMTEST:
            return
        with torch.no_grad():
            mine = vstarts[rank::world]
            vd = torch.stack([fast.window(joint, vdata, vloader, mine[i:i + 1].repeat_interleave(T.MEMBERS), WINDOW, set(),
                                       losses, mask, area, device, T.MEMBERS)[1]
                              for i in range(len(mine))]).mean(0)
        if world > 1:
            dist.all_reduce(vd); vd /= world; dist.all_reduce(tr); tr /= world
        valid = float(vd.mean(0).sum())                                   # ocean + ice: the training objective
        improved = valid < best
        best, since = (valid, 0) if improved else (best, since + 1)
        if rank == 0:
            d = lambda i: vd[min(i, len(vd) - 1)]
            row = [epoch + 1, updates, tr[0], tr[1], valid, vd[:, 0].mean(), vd[:, 1].mean(), d(0)[0], d(9)[0], d(39)[0],
                   d(0)[1], d(9)[1], d(39)[1], int(improved), (time.time() - t0) / 60]
            with open(log, "a") as f:
                f.write(",".join(f"{float(x):.5g}" for x in row) + "\n")
            print(f"VALID epoch {epoch + 1}: {valid:.4f}{' best' if improved else f' (no gain for {since})'}; ocean "
                  f"{row[5]:.4f} (d1 {row[7]:.4f} d10 {row[8]:.4f} d40 {row[9]:.4f}); ice {row[6]:.4f} (d1 {row[10]:.4f} "
                  f"d10 {row[11]:.4f} d40 {row[12]:.4f}); {row[14]:.1f} min", flush=True)
            weights = {"network": step.network.state_dict(), "ice": ice.unet.state_dict(), "epoch": epoch + 1}
            if improved:
                torch.save(weights, str(RUN / "best.pt") + ".tmp"); os.replace(str(RUN / "best.pt") + ".tmp", RUN / "best.pt")
            torch.save({**weights, "optimizer": opt.state_dict(), "scaler": scaler.state_dict(), "updates": updates,
                        "best": best, "since": since}, str(ckpt) + ".tmp")
            os.replace(str(ckpt) + ".tmp", ckpt)
        if since >= PATIENCE or epoch + 1 >= MAX_EPOCHS:
            if rank == 0:
                why = f"no gain for {PATIENCE} epochs" if since >= PATIENCE else f"{MAX_EPOCHS} epochs"
                print(f"STOP after epoch {epoch + 1}: {why}; best {best:.4f}", flush=True)
                (RUN / "DONE").touch()
            break
        if time.time() + 1.5 * (time.time() - t0) + 300 > deadline:          # no room for another epoch
            if rank == 0:
                print(f"out of time after epoch {epoch + 1}: resubmitting", flush=True)
                (RUN / "RESUME").touch()
            break
    if world > 1:
        dist.barrier()


@torch.no_grad()
def free_run(joint, data, loader, device, forcing_days, label, truth=True):
    """one free run from ACCESS-OM2's state at the start of forcing_days[0], driven by the forcing of forcing_days in
    order. Daily rows: hemispheric ice area / volume (emulator, and CICE where truth), global and Ross / Weddell shelf
    column heat (emulator, and ACCESS-OM2 where truth); monthly-mean maps (C, N) float32 (column heat, J/m2, overflows float16) of the ocean's 6 fields
    (heat, salt, SST, SSS, u, v), the emulator's ice area fraction, ice volume and snow volume (summed over the 5
    categories, daily means), and where truth CICE's same three. -> saved to RUN/free_<label>.pt as it goes."""
    c = joint.step.coupler
    d0 = forcing_days[:1]
    memory = data.true_start(d0, c.to_grid)
    l2, frazil, parts = data.ice_start(d0, device)
    ice_prev, ice_cur = l2[:, :18], l2[:, 18:]
    g = data.grid
    lat = torch.as_tensor(np.broadcast_to(g.latitude[:, None], g.mask.shape).ravel()[g.ocean_cells].copy(), device=device)
    lon = torch.as_tensor(np.broadcast_to(g.longitude[None, :], g.mask.shape).ravel()[g.ocean_cells].copy(), device=device) % 360
    area = joint.ice.area.float()
    regions = {"global": torch.ones_like(lat, dtype=torch.bool), "ross": (lat < -72) & (lon > 160) & (lon < 210),
               "weddell": (lat < -70) & ((lon > 300) | (lon < 20))}
    heat = lambda x, m: float((x[0] * c.cell_area * m).sum() / (c.cell_area * m).sum() / 1e9)       # GJ/m2
    rows, monthly, msum, mcount, month = [], [], 0.0, 0, None
    recent, grid = [], data.grid
    out = RUN / f"free_{label}.pt"
    # the run's whole state every STATE_EVERY days (RUN/state_<label>_<day>.pt, the last 3 kept): FREE_FROM=<day>
    # (or "last") carries on from one, e.g. with DIAG=1 just before a blow-up, instead of from the start
    first, frm = 0, os.environ.get("FREE_FROM")
    if frm:
        snaps = sorted(RUN.glob(f"state_{label}_*.pt"), key=lambda q: int(q.stem.rsplit("_", 1)[1]))
        snap = snaps[-1] if frm == "last" else RUN / f"state_{label}_{int(frm)}.pt"
        st = torch.load(snap, map_location=device, weights_only=False)
        (first, memory, ice_prev, ice_cur, parts, frazil, rows, monthly, msum, mcount, month) = (
            st[k] for k in ("day", "memory", "ice_prev", "ice_cur", "parts", "frazil", "rows", "monthly", "msum",
                            "mcount", "month"))
        torch.cuda.set_rng_state(st["rng"].cpu(), device)
        print(f"FREE {label} carries on from day {first} ({snap.name})", flush=True)
    loader.request(forcing_days[first:first + 1])
    t0 = time.time()
    for i in range(first, len(forcing_days)):
        di = loader.get()
        if i + 1 < len(forcing_days):
            loader.request(forcing_days[i + 1:i + 2])
        blocks = memory.ring.unflatten(1, (2, nat.MEMORY_BLOCK_DAYS)).mean(2)
        acc, ice_acc = 0.0, 0.0
        # the previous step's normalisation carried on (fast.FastJoint), except across a jump in the forcing's calendar
        # (the control's repeat) and at the first step
        follows = i > first and int(forcing_days[i]) == int(forcing_days[i - 1]) + 1
        for k in range(nat.STEPS_PER_DAY):
            inputs = npl.step_inputs(di, k)
            carry = joint.carry if (k > 0 or follows) else None
            with torch.autocast("cuda", dtype=torch.float16):
                pred, ice_new, parts, _, frazil = joint(memory.last2, blocks, ice_prev, ice_cur, parts, frazil, inputs,
                                                        carry)
            pred = pred.float()
            acc = acc + c.physical(c.at_ocean(pred).double(), inputs["steps"])
            ice_acc = ice_acc + ice_new.float()
            memory = memory.advance(pred, inputs["steps"], c)
            ice_prev, ice_cur = ice_cur, ice_new
        oc = (acc / nat.STEPS_PER_DAY)[0]
        ice_day = (ice_acc / nat.STEPS_PER_DAY)[0]                 # daily means, as CICE's ice_truth
        ea, ev, es = ice_day[icep.A].sum(0), ice_day[icep.V].sum(0), ice_day[icep.S].sum(0)
        ti = di["ice_truth"][0]
        hemi = lambda x: [float((x * area * (lat > 0)).sum() / 1e12), float((x * area * (lat < 0)).sum() / 1e12)]
        row = {"day": int(forcing_days[i]), "area": hemi(ea), "volume": hemi(ev),
               "heat": {r: heat(oc, m) for r, m in regions.items()}}
        if truth:
            mean, std = c.normalisation.state(inputs["steps"][:1] - nat.STEPS_PER_DAY // 2)
            tr = (data.day_z(forcing_days[i:i + 1]).double() * std + mean)[0]
            row.update(area_cice=hemi(ti[icep.A].sum(0)), volume_cice=hemi(ti[icep.V].sum(0)),
                       heat_access={r: heat(tr, m) for r, m in regions.items()})
        rows.append(row)
        m = str(np.datetime64(f"{nat.FIRST_YEAR}-01-01") + np.timedelta64(int(forcing_days[i]), "D"))[:7]
        if month is not None and m != month:
            monthly.append((month, (msum / mcount).float().cpu()))
            msum, mcount = 0.0, 0
        month = m
        maps = [oc.float(), ea[None], ev[None], es[None]]
        if truth:       # CICE's area, volume, snow, then ACCESS-OM2's 6 ocean fields: the error maps' reference
            maps += [ti[icep.A].sum(0)[None], ti[icep.V].sum(0)[None], ti[icep.S].sum(0)[None], tr.float()]
        msum, mcount = msum + torch.cat(maps).float(), mcount + 1
        zc = c.at_ocean(pred.float())[0]                                           # (6, N) z of the day's last step
        if DIAG:        # where the run departs: each day the largest |z| of each ocean field and its cell
            big = zc.abs().nan_to_num(float("inf")).max(1)
            cell = grid.ocean_cells[big.indices.cpu().numpy()]
            jj, ii = np.unravel_index(cell, grid.mask.shape)
            print(f"DIAG {label} day {i + 1} " + " ".join(f"{v}:{float(big.values[v]):.1f}@({int(jj[v])},{int(ii[v])})"
                                                       for v in range(zc.shape[0]))
                  + f" ice max A {float(ice_day[icep.A].sum(0).max()):.2f} V {float(ice_day[icep.V].sum(0).max()):.1f}",
                  flush=True)
        recent.append({"day": i + 1, "oc": oc.float().cpu(), "ice": ice_day.float().cpu(), "z": zc.cpu()})
        del recent[:-20]
        if not torch.isfinite(pred).all():
            print(f"FREE {label} non-finite on day {i + 1}: its last 20 days in diag_{label}.pt", flush=True)
            torch.save(recent, RUN / f"diag_{label}.pt")
            partial = monthly + [(month, (msum / mcount).float().cpu())]
            torch.save({"rows": rows, "monthly": partial}, str(out) + ".tmp"); os.replace(str(out) + ".tmp", out)
            break
        if (i + 1) % STATE_EVERY == 0:
            torch.save({"day": i + 1, "memory": memory, "ice_prev": ice_prev, "ice_cur": ice_cur, "parts": parts,
                        "frazil": frazil, "rows": rows, "monthly": monthly, "msum": msum, "mcount": mcount,
                        "month": month, "rng": torch.cuda.get_rng_state(device)}, RUN / f"state_{label}_{i + 1}.pt")
            for old in sorted(RUN.glob(f"state_{label}_*.pt"), key=lambda q: int(q.stem.rsplit("_", 1)[1]))[:-3]:
                old.unlink()
        if (i + 1) % 365 == 0 or i == len(forcing_days) - 1:
            partial = monthly + [(month, (msum / mcount).float().cpu())]       # the month in progress, so far
            torch.save({"rows": rows, "monthly": partial}, str(out) + ".tmp"); os.replace(str(out) + ".tmp", out)
            msg = (f"FREE {label} day {i + 1} ({m}): ice area N {row['area'][0]:.2f} S {row['area'][1]:.2f} M km2, volume "
                   f"N {row['volume'][0]:.1f} S {row['volume'][1]:.1f} 10^3 km3; heat global {row['heat']['global']:.3f} "
                   f"Ross {row['heat']['ross']:.2f} Weddell {row['heat']['weddell']:.2f} GJ/m2")
            if truth:
                msg += (f" | CICE area N {row['area_cice'][0]:.2f} S {row['area_cice'][1]:.2f}; ACCESS heat global "
                        f"{row['heat_access']['global']:.3f} Ross {row['heat_access']['ross']:.2f} Weddell "
                        f"{row['heat_access']['weddell']:.2f}")
            print(msg + f"; {(time.time() - t0) / 60:.0f} min", flush=True)
    monthly.append((month, (msum / max(mcount, 1)).float().cpu()))
    torch.save({"rows": rows, "monthly": monthly}, str(out) + ".tmp"); os.replace(str(out) + ".tmp", out)


def eval_main():
    rank, world, device = npl.setup()
    grid, normalisation, step, ice, joint, *_ = build(device)
    s = torch.load(RUN / "best.pt", map_location=device, weights_only=False)
    T.load_noisy(step.network.tendency_network, {k[len("tendency_network."):]: v for k, v in s["network"].items()}); T.load_noisy(ice.unet, s["ice"])
    # the free runs' noise: SEED=k gives the k-th realisation (labels test_s<k>, control_s<k>); unset, torch's default
    # seed (every evaluation the same realisation)
    seed = os.environ.get("SEED")
    tag = f"_s{seed}" if seed else ""
    if seed:
        torch.manual_seed(int(seed))
    if rank == 0:
        print(f"evaluating {RUN / 'best.pt'} (epoch {s['epoch']})", flush=True)
        a, b = day_of(TEST[0]), day_of(TEST[1])
        if SMOKE:
            b = a + 10
        years = range(int(TEST[0][:4]) - 1, int(TEST[1][:4]) + 1)
        data = Data(years, grid, normalisation, device)
        free_run(joint, data, T.JointLoader(data, npl.GridTables(grid, device), device), device,
                 torch.arange(a, b + 1), "test" + tag)
    elif rank == 1:
        a, b = day_of(CONTROL[0]), day_of(CONTROL[1])
        year = torch.arange(a, b + 1)
        days = year.repeat(CONTROL_REPEATS if not SMOKE else 1)[: (10 if SMOKE else None)]
        data = Data(range(int(CONTROL[0][:4]) - 1, int(CONTROL[1][:4]) + 1), grid, normalisation, device)
        free_run(joint, data, T.JointLoader(data, npl.GridTables(grid, device), device), device, days, "control" + tag,
                 truth=False)
    # no barrier: the test runs hours longer than the control, past the collective timeout


if __name__ == "__main__":
    (eval_main if os.environ.get("MODE") == "eval" else train_main)()
