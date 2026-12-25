"""
The full joint MOM5+CICE run, pared back (v5, 2026-12-17; fast.py's header says what went): train 1970-2003, validate
2004 (40-day windows from ACCESS-OM2's state), test: one free run from ACCESS-OM2's state on 1 February 2005 to
30 November 2018; control: the May 1990 - April 1991 forcing repeated 10 times.
From random weights, the same on every GPU. Curriculum (STAGES): 3-day, then 10-day, then 40-day windows. Losses: the
fair CRPS of MEMBERS members and the spectral loss along both grid directions, nothing else. Early stopping on the 2004
loss after PATIENCE epochs without gain in the last stage. Every epoch's weights are kept (RUN/snapshots).
Every epoch the HEALTH line: the weights equal on every GPU, both networks respond, and what the ocean network does to
2-, 3- and 4-cell stripes in the currents (growth a day; > 0 grows) and how much its answer depends on the offset.

    MODE=train srun ... python -u full.py
    MODE=eval  srun -n 2 ... python -u full.py (rank 0 the test free run, rank 1 the control)
"""
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed as dist
import torch._inductor.config as inductor_config
inductor_config.triton.coalesce_tiling_analysis = False   # its sympy rounding fails on the coupled step ("Expected a number but got Add")

import train as T
from train import nat, npl, icep
import fast
import cwt

ROOT = T.ROOT
RUN = ROOT / "native" / os.environ.get("JOINT_RUN", "joint_v10")
TRAIN_YEARS, VALID_YEAR = (1970, 2003), 2004
if os.environ.get("TRAIN_YEARS"):        # v16d: e.g. TRAIN_YEARS=1970-1979 VALID_YEAR=1980 (a quick run on the years staged first)
    TRAIN_YEARS = tuple(int(x) for x in os.environ["TRAIN_YEARS"].split("-")); VALID_YEAR = int(os.environ.get("VALID_YEAR", TRAIN_YEARS[1] + 1))
TEST = ("2005-02-01", "2018-11-30")
CONTROL, CONTROL_REPEATS = ("1990-05-01", "1991-04-30"), 10
WINDOW, GRAD_DAYS = 40, 10
BATCHES_PER_EPOCH = int(os.environ.get("UPDATES_PER_EPOCH", "8"))               # x GLOBAL_BATCH = 2048 samples an epoch, ~ the pilot's 1920
GLOBAL_BATCH = int(os.environ.get("GLOBAL_BATCH", "256"))   # samples an update over every GPU: 4 a GPU on 8 nodes (57.9 GiB of the GCD's 64 with
                                    # the fused step), 2 on 16 (36.1 GiB; an update 17 s against 34: time ~ batch,
                                    # so 16 nodes halve an epoch, 2026-12-14)
BATCH_PER_GPU = 0                   # 0: GLOBAL_BATCH / the number of GPUs
                                    # (8 ran out; measured 2026-12-13, MEMTEST)
MAX_EPOCHS, PATIENCE = int(os.environ.get("EPOCHS", "200")), 10
W_LARGE = float((RUN / "W_LARGE").read_text() if (RUN / "W_LARGE").exists() else os.environ.get("W_LARGE", "1"))   # a run's own file first (2026-12-18)      # the large-error loss's weight against CRPS (pull.py)
W_OCEAN, W_ICE = 2.0, 2.0      # the wavelet spectral losses' weights against CRPS: equal pull at 0.9-2.4 (ocean), 1.4-3.3 (ice), days 1 and 10 (pull.py)
LR_OCEAN = LR_ICE = 1e-4            # the pilot's, at its batch
WARMUP_UPDATES = 16                 # 2 epochs
# a fresh start's rollouts (v4, 2026-12-16): short windows first, (epochs, days, updates an epoch); then WINDOW days
STAGES = [(6, 3, 32)]
# v11i (2026-12-21): 10-day windows from epoch 7 on, never 40. Three runs broke within 2-4 epochs of the 40-day windows
# (v11e bare, v11f pool, v11g bare with each day over its lead time's typical loss): validation 0.70 -> 2-4. Every run
# was healthy on 10-day windows, and its 40-day validation (d40) improved through them. Validation keeps 40 days
TRAIN_WINDOW, TRAIN_UPDATES = 10, 12
UPDATE_SCALE = int(os.environ.get("UPDATE_SCALE", "1"))     # x the updates an epoch (a smaller GLOBAL_BATCH: more of them)
SHARES = 128                        # the start days in this many contiguous shares; a GPU holds one at a time, the next each
                                    # epoch when there are fewer GPUs (2 nodes: every share in 8 epochs)
SMOKE = os.environ.get("SMOKE") == "1"
# the drifted pool (2026-12-18): states of free runs of the training's own latest weights, up to 10 years from ACCESS-OM2's,
# that a share of the updates start from (pool_main writes them, train_main reads them)
OOR_SHARE = float(os.environ.get("OOR_SHARE", "0"))         # v16: of the updates, out-of-range windows (fast.oor_patches), from OOR_FROM
OOR_FROM = int(os.environ.get("OOR_FROM", "2"))
POOL_SHARE = float(os.environ.get("POOL_SHARE", "0"))       # of the updates, from POOL_FROM (0-based epoch, the 10-day stage)
POOL_FROM, POOL_EVERY, POOL_YEARS, POOL_KEEP, POOL_STALE = 6, 10, 10, 5000, 3   # a state every 10 days; at most 1500 kept;
POOL_LIMIT = 10.0           # a run stops where a cell goes 10 x its ACCESS-OM2 1970-2003 range beyond that range (or is non-finite);
                            # |z| > 100 stopped runs at cells of tiny spread 0.02% off ACCESS-OM2 (2026-12-18) | states of weights 3+ epochs old unused
POOL_PRE_DAYS = 10          # a blown-up pool run keeps its states of 2, 4, .. 10 days before (marked _pre; 2026-12-18)
POOL_PRE_SHARE = 0.5
# v11g (2026-12-21): each gradient day of a window from ACCESS-OM2 weighted by ref / (the typical loss at its lead
# time), at most 1; ref the typical loss of days 1-10. From 40-day windows (epoch 13) on, the gradient days start from
# up to 39 days of the model's own drift, and their losses (d40 ~2x d10) took over the clipped update: v11e bare's and
# v11f pool's gradients went 1 -> 10-25 and their validation 0.70 -> 4 within 4 epochs, in both runs. The typical
# loss: a running mean (0.9 an update, over the GPUs) of each lead day's loss, kept in the checkpoint; to begin with,
# v11e bare's epoch-14 validation (ocean + ice at days 1, 10, 40), linear between
DAY_SCALE0 = (0.2065, 0.5237, 1.0212)
POOL_WEIGHT = float(os.environ.get("POOL_WEIGHT", "0.12"))   # v11f (2026-12-20): a pool window's loss x this. v11e's pool windows' wavelet
                            # loss ran 7-9x the ACCESS windows' (epochs 7-9: 0.51, 0.40, 0.49 vs ~0.055): one GPU in four on a
                            # pool state set the clipped update's direction; the gradient crept 1 -> 12 in epoch 9 and in epoch
                            # 10 the run's own windows from ACCESS-OM2 had 745 cells a day beyond their range (bare: 15)        # the share of pool picks from those, where a GPU has any
STATE_EVERY = 30                               # free runs: their whole state saved every 30 days (FREE_FROM)
DIAG = os.environ.get("DIAG") == "1"            # free runs: each day's largest |z| per ocean field and where; the last
                                                # 20 days saved (RUN/diag_<label>.pt) when the run goes non-finite
MEMTEST = int(os.environ.get("MEMTEST", "0"))   # > 0: one full-length update at this batch per GPU, print the peak, stop
if MEMTEST:
    BATCH_PER_GPU, BATCHES_PER_EPOCH = MEMTEST, 2      # the second update: the time without compilation
    RUN = ROOT / "native" / f"joint_memtest_{MEMTEST}"
if SMOKE:
    STAGES = []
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

    def __init__(self, years, grid, normalisation, device, keep=None):
        # keep="cpu": the daily z held in host memory, a day's copied over when read (the pool's 34 years beside the
        # training's own share: ~12 GB more on the GPU left too little with 7 GPUs a node)
        self.grid, self.normalisation, self.device = grid, normalisation, device
        self.keep = keep or device
        def path(y):
            return nat.NATIVE_CACHE / "ugrid" / f"trainu_{y}.pt"        # the corner velocities (ugrid/patch_u.py)
        years = sorted(years)
        self.years = {y: torch.load(path(y), weights_only=False, mmap=True) for y in years}
        self.first_day = nat.year_start_step(years[0]) // nat.STEPS_PER_DAY
        daily = []
        for y in years:
            x = self.years[y]["daily"]
            days = torch.arange(x.shape[0]) + nat.year_start_step(y) // nat.STEPS_PER_DAY
            for k in range(0, len(days), 64):
                # v20a (2026-12-24): the daily truth is the loss's target only: z in ACCESS-OM2's per-cell climatology
                # (fast.CLIM), so the loss keeps v19i's per-cell weighting; the networks' own scales are fixed (fast.py)
                mean, std = fast.CLIM[0].state((days[k:k + 64] * nat.STEPS_PER_DAY + nat.STEPS_PER_DAY // 2 - 1).to(device))
                daily.append(((x[k:k + 64].to(device).double() - mean) / std).half().to(self.keep))
        self.daily_z = torch.cat(daily)
        self.joint = {y: torch.load(T.ICE / f"joint3_{y}.pt", weights_only=False, mmap=True) for y in years}
        for y in years:
            self.joint[y].update(torch.load(T.ROOT / "ice" / "ugrid" / f"joint3u_{y}.pt", weights_only=False, mmap=True))
        self.atm9 = {y: torch.load(T.ICE / f"atm_{y}.pt", weights_only=False, mmap=True)["records"] for y in years}
        self.rheat = {y: torch.load(nat.NATIVE_CACHE / "ugrid" / f"rest_heat_v4_{y}.pt", weights_only=False, mmap=True)
                      for y in years}
        self.rtau = {y: torch.load(nat.NATIVE_CACHE / "ugrid" / f"rest_tau_u_{y}.pt", weights_only=False, mmap=True)
                     for y in years}
        # sea-surface height (ugrid/ingest_eta.py): daily z on the GPU, its files for the starts
        self.eta_norm = fast.ETA_FIXED          # v20a: the starts in the networks' fixed scales; the daily truth (loss) in fast.CLIM's
        self.eta = {y: torch.load(nat.NATIVE_CACHE / "ugrid" / f"eta_{y}.pt", weights_only=False, mmap=True) for y in years}
        ez = []
        for y in years:
            x = self.eta[y]["daily"]
            days = torch.arange(x.shape[0]) + nat.year_start_step(y) // nat.STEPS_PER_DAY
            m, sd = fast.CLIM[1].stats((days * nat.STEPS_PER_DAY + nat.STEPS_PER_DAY // 2 - 1).to(device))
            ez.append(((x.to(device).double() - m) / sd).half().to(self.keep))
        self.eta_daily_z = torch.cat(ez)

    def day_host(self, days):
        out = T.JointData.day_host(self, days)
        # the residual stress on MOM's corners (ugrid/prep_tau_u.py)
        S = nat.STEPS_PER_DAY
        for b, d in enumerate(torch.as_tensor(days).tolist()):
            y = int(nat.step_year(np.array([d * S]))[0])
            k = d - nat.year_start_step(y) // S
            out["rest"][b, :, 2:4] = self.rtau[y]["rest_tau"][k * S:(k + 1) * S]
        # the residual heat without the snow melt and pme heat, and nonpme (ugrid/prep_heat_v4.py)
        S = nat.STEPS_PER_DAY
        extra = torch.empty_like(out["rest"][:, :, :1])
        for b, d in enumerate(torch.as_tensor(days).tolist()):
            y = int(nat.step_year(np.array([d * S]))[0])
            k = d - nat.year_start_step(y) // S
            out["rest"][b, :, 0] = self.rheat[y]["rest_heat"][k * S:(k + 1) * S]
            extra[b, :, 0] = self.rheat[y]["nonpme"][k * S:(k + 1) * S]
        out["rest"] = torch.cat([out["rest"], extra], 2)          # (B, S, 6, N): nonpme last
        return out

    def eta_day_z(self, days):
        return self.eta_daily_z[torch.as_tensor(days, device=self.keep) - self.first_day].to(self.device).float()

    def eta_start(self, days, to_grid):
        """eta at the end of the last two steps before each day (B, 2, H, W) z"""
        out = []
        for d in torch.as_tensor(days).tolist():
            y = int(nat.step_year(np.array([(d - 1) * nat.STEPS_PER_DAY]))[0])
            k = d - 1 - nat.year_start_step(y) // nat.STEPS_PER_DAY
            out.append(self.eta[y]["day_last2"][k])
        x = torch.stack(out).to(self.device).double()                                  # (B, 2, N)
        steps = torch.as_tensor(days, device=self.device)[:, None] * nat.STEPS_PER_DAY + torch.tensor([-2, -1], device=self.device)
        m, sd = self.eta_norm.stats(steps.flatten())
        z = ((x.flatten(0, 1) - m) / sd).view(x.shape).float()
        return to_grid(z)

    def fast_start(self, days, device, given=None):
        """v14: the barotropic state (b, U, V) (B, H, W) at the start of each day: ACCESS-OM2's own winds through baro.py
        (hindcast.py); given: a pool state's own where it has one (a list of (3, H, W) or None)"""
        if not hasattr(self, "fast_years"):
            self.fast_years = {}
        out, (H, W) = [], self.grid.mask.shape
        for n, d in enumerate(torch.as_tensor(days).tolist()):
            if given is not None and given[n] is not None:
                out.append(given[n].to(device).double()); continue
            y = int(nat.step_year(np.array([d * nat.STEPS_PER_DAY]))[0])
            if y not in self.fast_years:
                self.fast_years[y] = torch.load(nat.NATIVE_CACHE / "ugrid" / f"fast_{y}.pt", weights_only=False, mmap=True)["fast"]
            x = torch.zeros(3, H * W, dtype=torch.float64)
            x[:, torch.as_tensor(np.asarray(self.grid.ocean_cells))] = self.fast_years[y][d - nat.year_start_step(y) // nat.STEPS_PER_DAY].double()
            out.append(x.view(3, H, W).to(device))
        return tuple(torch.stack(out).unbind(1))

    def day_z(self, days):
        return self.daily_z[torch.as_tensor(days, device=self.keep) - self.first_day].to(self.device).float()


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
            host = self.day_host(days)
            if self.cache is None:
                # the block it replaces lends its memory (cached(): 2026-12-20, v11 bare ran out of GPU memory each time a
                # new block was allocated beside the old); the first one allocated with room for a few more days
                old = _REUSE.pop("block", None)
                fits = old is not None and all(old[key].shape[0] >= self.n and old[key].shape[1:] == host[key].shape[1:]
                                               and old[key].dtype == host[key].dtype for key in self.KEYS)
                self.base = old if fits else {key: torch.empty((self.n + 16,) + tuple(host[key].shape[1:]), dtype=host[key].dtype,
                                                               device=device) for key in self.KEYS}
                self.cache = {key: self.base[key][:self.n] for key in self.KEYS}
                del old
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
    # u, v's statistics fitted on the corner velocities (ugrid/fit_norm_u.py)
    u = torch.load(nat.NATIVE_CACHE / "ugrid" / "normalisation_u.pt", weights_only=False)
    with torch.no_grad():
        normalisation.state_mean[:, 4:6] = u["state_mean"].to(device).double()
        normalisation.state_var[:, 4:6] = u["state_var"].to(device).double()
        normalisation.state_std_floor[4:6] = u["state_std_floor"].to(device).double()
        normalisation.tendency_std[4:6] = u["tendency_std"].to(device).double()
    from Emulator.om2_loss_functions import field_loss, SPECTRAL_BANDS_PER_DECADE
    # the fair CRPS of the members; the spectral loss along the rows and along the columns, each the mean over variables
    H, W = grid.mask.shape
    along_j = {"ocean": fast.spectral_loss_j(H, W, (4, 5), SPECTRAL_BANDS_PER_DECADE),
               "ice": fast.spectral_loss_j(H, W, (3, 4), SPECTRAL_BANDS_PER_DECADE)}
    umask = coupler.to_grid(torch.load(Path(fast.__file__).parent / "vbound" / "velocity_stats_u.pt",
                                       weights_only=False)["umask"].float().to(device)[None, None])[0, 0]
    losses = (lambda **k: field_loss(method="crps" if k["n_members"] > 1 else "mse", **k), 
              (W_OCEAN, cwt.MorletLoss(mask.view(H, W), umask, (4, 5), 7), W_ICE, cwt.MorletLoss(mask.view(H, W), umask, (3, 4), 5),
               losses[1][1], along_j, W_LARGE, fast.LargeErrorLoss(coupler.to_grid(torch.load(
                   nat.NATIVE_CACHE / "ugrid" / "cell_std_v10.pt", weights_only=False)["limit"].float().to(device)[None])[0], mask)))   # k x the cell's std (cell_std.py, 2026-12-18)
    step = T.JointStep(nat.native_network(npl.WIDTH_MULTIPLIER), coupler)
    with torch.random.fork_rng():       # the same random start for every run (the noise's generators are put back after)
        torch.manual_seed(20261217)
        step.network, ice_network = fast.networks(grid.mask.shape)          # the forward UNets (unet.py), random weights
    step = step.to(device=device, memory_format=torch.channels_last)
    lat = torch.from_numpy(np.broadcast_to(grid.latitude[:, None], grid.mask.shape).ravel()[grid.ocean_cells].copy()).float()
    ice = icep.IceStep(grid.mask, torch.from_numpy(grid.ocean_cells).long(), torch.from_numpy(grid.area).float(), lat,
                       torch.load(ROOT / "ice" / "stats_1970.pt")).to(device)
    ice.unet = ice_network.to(device=device, memory_format=torch.channels_last)
    # the whole coupled step compiled as one function (fast.FastJoint): 0.65 against 1.16 s a day without gradient,
    # 2.19 against 4.15 s with (diag/fasttest.py, 2026-12-14)
    inner = T.Joint(step, ice, grid, device).to(device)
    # the merged stress onto MOM's corners, not back onto the t-cells (stress_grid_u)
    import stress_grid_u
    ar = torch.load(Path(fast.__file__).parent / "vbound" / "cice_areas.pt", weights_only=False)
    inner.stress_ops = tuple(m.to(device) for m in stress_grid_u.cice_ops_u(grid.ocean_cells, grid.mask,
                                                                             ar["tarea"].numpy(), ar["uarea"].numpy()))
    joint = fast.FastJoint(inner)
    return grid, normalisation, step, ice, joint, losses, mask, area


# one process, many runs (worker.py, 2026-12-16): the process group, the built (compiled) model and the GPU-held data
# kept between runs, so a run after the first skips the ~2 min setup and tracing and the data load. A single run
# (step.sh train) builds them once, as before.
_CTX, _DATA = {}, {}


def context():
    if not _CTX:
        rank, world, device = npl.setup()
        _CTX.update(rank=rank, world=world, device=device, built=build(device))
    return _CTX


_REUSE = {}


def cached(key, make_data, make_loader):
    """the GPU-held data for key ((kind, lo, hi)), kept for the next run; another key of the same kind replaces it, in
    its memory where it fits"""
    if key not in _DATA:
        for k in [k for k in _DATA if k[0] == key[0]]:
            if k[0] == "train" and hasattr(_DATA[k][0], "base"):
                _REUSE["block"] = _DATA[k][0].base
            del _DATA[k]
        # the old block's last references can sit in reference cycles (frames, tracebacks): collected before the new one
        # is loaded, or both are on the GPU at once (v11 bare ran out of memory at its epoch boundaries, 2026-12-20)
        import gc; gc.collect()
        torch.cuda.empty_cache()
        d = make_data()
        _REUSE.pop("block", None)
        _DATA[key] = (d, make_loader(d))
    return _DATA[key]


def stage(epoch):
    """-> (window days, gradient days, updates) of this epoch, and whether it is the full-length stage"""
    if not MEMTEST:
        for n, days, n_updates in STAGES:
            if epoch < n:
                return days, min(days, GRAD_DAYS), n_updates * UPDATE_SCALE, False
            epoch -= n
    return (WINDOW, GRAD_DAYS, BATCHES_PER_EPOCH * UPDATE_SCALE, True) if MEMTEST else (TRAIN_WINDOW, min(TRAIN_WINDOW, GRAD_DAYS), TRAIN_UPDATES * UPDATE_SCALE, True)


@torch.no_grad()
def same_start(step, ice, world):
    """every GPU takes rank 0's weights: the random initialisation differs between processes (no seed is set), and
    averaged gradients of 128 different networks taught none of them (joint_u2f, joint_u3, 2026-12-16)"""
    if world > 1:
        for t in [*step.network.parameters(), *step.network.buffers(), *ice.unet.parameters(), *ice.unet.buffers()]:
            dist.broadcast(t.data, 0)


@torch.no_grad()
def health(step, ice, world, rank, epoch):
    """each epoch: the networks equal on every GPU; their outputs respond to their inputs (two smooth random inputs; a
    dead network answers every input alike); the ocean network's change a day of a stripe 2, 3, 4 cells wide in u along
    j and along i (its projection on the stripe x 16 steps: < 0 damps, > 0 grows); and how far its answer moves with
    the offset of the 4x4 blocks (rms difference between two offsets / rms answer)"""
    flat = torch.cat([p.detach().flatten() for m in (step.network, ice.unet) for p in m.parameters()])
    hi, lo = flat.clone(), flat.clone()
    if world > 1:
        dist.all_reduce(hi, op=dist.ReduceOp.MAX); dist.all_reduce(lo, op=dist.ReduceOp.MIN)
    if rank == 0:
        gen, said, dev = torch.Generator().manual_seed(0), [], flat.device
        for name, net, m in (("ocean", step.network, step.coupler.mask), ("ice", ice.unet, ice.mask)):
            m = m.float()
            x = F.interpolate(torch.randn(2, net.c_in, 20, 24, generator=gen), tuple(m.shape), mode="bilinear").to(dev)
            at = lambda x, j, i: net(x, m, net.grid.offsets(len(x), dev, (j, i))).float() * m
            y = at(x, 0, 0)
            r = float((y[0] - y[1]).std())
            said.append(f"{name} response {r:.3g}" + (" DEAD" if not r > 1e-5 else ""))
            said.append(f"offset {float((at(x, 1, 1) - y).std() / y.std().clamp(min=1e-12)):.2f}")
            if name == "ocean":
                J, I = torch.meshgrid(*(torch.arange(n, device=dev).float() for n in m.shape), indexing="ij")
                scale = float(step.coupler.normalisation.tendency_std[4])
                for ax, X in (("j", J), ("i", I)):
                    rates = []
                    for L in (2, 3, 4):
                        st = torch.cos(2 * np.pi * X / L + (np.pi / 4 if L == 4 else 0.0)) * m
                        z = x.clone(); z[:, [4, 10]] += 0.05 * st
                        d = (at(z, 0, 0) - y)[:, 4] * scale / 0.05
                        rates.append(float(16 * (d * st).sum() / (2 * st.pow(2).sum())))
                    said.append(f"stripes along {ax} (2, 3, 4 cells) " + " ".join(f"{q:+.2f}" for q in rates) + "/day"
                                + (" GROWS" if max(rates) > 0.02 else ""))
        print(f"HEALTH epoch {epoch}: largest weight difference between GPUs {float((hi - lo).max()):.2g}; " + "; ".join(said), flush=True)


def watch_report(seen, world, rank, device, epoch):
    """CHECK lines: what the single validation score hides (2026-12-17)"""
    names = ("heat", "salt", "SST", "SSS", "u", "v")
    for day in fast.WATCH_DAYS:
        zero = (torch.zeros(3, 8, 6, device=device, dtype=torch.float64), torch.zeros(2, 6, device=device, dtype=torch.float64))
        o, f = (sum(x) for x in zip(*[w.get(day, zero) for w in seen]))
        if world > 1:
            dist.all_reduce(o); dist.all_reduce(f)
        if rank == 0:
            o, f = o.cpu(), f.cpu()
            r = lambda a, b: " ".join(f"{n} {float(x):.2f}" for n, x in zip(names, a / b))
            print(f"CHECK epoch {epoch} day {day + 1}: " + "; ".join(
                f"fine noise x ACCESS along i, {g}: {r(o[q, 0], o[q, 1])}; along j, {g}: {r(o[q, 2], o[q, 3])}"
                for q, g in enumerate(fast.WATCH_REGIONS)) + f"; large scales x ACCESS: {r(o[0, 4], o[0, 5])}"
                f"; spread / error: {r(o[0, 6], o[0, 7])}; step flip share: {r(f[0].sqrt(), f[1].sqrt())}", flush=True)


def pool_index(lo, hi, newest):
    """the pool's states dated in [lo, hi) of weights from epoch newest - POOL_STALE or later: [(path, date)]"""
    out = []
    for p in (RUN / "pool").glob("d*_a*_e*.pt"):
        d, a, e = (int(x[1:]) for x in p.stem.split("_")[:3])
        if lo <= d < hi and e >= newest - POOL_STALE:
            out.append((p, d))
    return out


def pool_start(chosen, device):
    """the chosen states, batched and repeated for the members"""
    s = [torch.load(p, map_location=device, weights_only=False) for p, _ in chosen]
    return {k: torch.cat([x[k] for x in s]).repeat_interleave(T.MEMBERS, 0)
            for k in ("last2", "eta2", "ice_prev", "ice_cur", "parts", "frazil")} | {
            "fast": [x.get("fast") for x in s for _ in range(T.MEMBERS)]}


LONG = os.environ.get("LONG") == "1"


@torch.no_grad()
def pool_main():
    """MODE=pool, one GPU beside a training run (step.sh pool): free runs of the run's latest weights (snapshots/), each
    from ACCESS-OM2's state on a random training day for up to POOL_YEARS years or until it runs away (|z| > POOL_LIMIT,
    or non-finite), the whole state every POOL_EVERY days into RUN/pool/d<date>_a<age>_e<epoch>_<n>.pt; the weights
    reloaded when a new epoch's appear; the oldest states beyond POOL_KEEP deleted"""
    rank, world, device = npl.setup()
    grid, normalisation, step, ice, joint, *_ = build(device)
    c = step.coupler
    deadline = float(os.environ.get("DEADLINE", "inf"))
    (RUN / "pool").mkdir(parents=True, exist_ok=True)
    first_day = nat.year_start_step(TRAIN_YEARS[0]) // nat.STEPS_PER_DAY + nat.MEMORY_DAYS
    last_day = nat.year_start_step(TRAIN_YEARS[1] + 1) // nat.STEPS_PER_DAY - WINDOW      # a window from any state ends in the data
    yrs_ = range(TRAIN_YEARS[0], TRAIN_YEARS[1] + 1)
    if LONG and os.environ.get("LONG_YEARS"):        # v16d: a long run loads only its own years (all 34 took 45 min from /scratch)
        y0_ = int(os.environ.get("LONG_START", "1980-04-01")[:4]) - 1; yrs_ = range(y0_, min(y0_ + int(os.environ["LONG_YEARS"]), TRAIN_YEARS[1] + 1))
        last_day = min(last_day, nat.year_start_step(yrs_[-1] + 1) // nat.STEPS_PER_DAY - 2)
    data = Data(yrs_, grid, normalisation, device)
    loader = T.JointLoader(data, npl.GridTables(grid, device), device)
    rng, have, n_run = np.random.default_rng(int(time.time()) % 100000), None, 0
    span = torch.load(nat.NATIVE_CACHE / "ugrid" / "cell_range_v7.pt", weights_only=False)
    lo, hi = (span[k].double().to(device) for k in ("lo", "hi"))                  # (7, N) z
    width = (hi - lo).clamp(min=1.0)
    def weights():
        nonlocal have
        snaps = sorted((RUN / "snapshots").glob("epoch_*.pt"))
        if snaps and snaps[-1] != have:
            s = torch.load(snaps[-1], map_location=device, weights_only=False)
            step.network.load_state_dict(s["network"]); ice.unet.load_state_dict(s["ice"]); have = snaps[-1]
            print(f"POOL weights of epoch {s['epoch']}", flush=True)
        return int(have.stem.split("_")[1]) if have else None
    while time.time() < deadline - 300:
        epoch = weights()
        if epoch is None:
            time.sleep(60); continue
        d0 = int(rng.integers(first_day, last_day - POOL_EVERY)); n_run += 1
        if LONG: d0 = day_of(os.environ.get("LONG_START", "1980-04-01"))
        days = torch.arange(d0, min(d0 + int(365.25 * POOL_YEARS), last_day))
        d = days[:1]
        last2 = data.true_start(d, c.to_grid).last2
        l2, frazil, parts = data.ice_start(d, device)
        ice_prev, ice_cur = l2[:, :18], l2[:, 18:]
        eta2 = data.eta_start(d, c.to_grid)
        joint.fast = data.fast_start(d, device)
        if LONG and os.environ.get("LONG_STATE"):       # restart a free run from one of its saved states (RUN/pool/d<date>_a<age>_...pt), at that date
            st_ = torch.load(os.environ["LONG_STATE"], map_location=device, weights_only=False)
            last2, eta2, ice_prev, ice_cur, parts, frazil = (st_[k].to(device) for k in ("last2", "eta2", "ice_prev", "ice_cur", "parts", "frazil"))
            joint.fast = tuple(st_["fast"].to(device).chunk(len(joint.fast), 0))
            print("LONG restart from", os.environ["LONG_STATE"], "at", str(np.datetime64("1970-01-01") + int(days[0])), flush=True)
        loader.request(days[:1]); why, t0, before = "10 years", time.time(), "none"
        recent = []         # the last POOL_PRE_DAYS days' states (the start of the next day each): saved if the run blows up
        for i in range(len(days)):
            di = loader.get()
            if i + 1 < len(days):
                loader.request(days[i + 1:i + 2])
            for k in range(nat.STEPS_PER_DAY):
                carry = joint.carry if (k > 0 or i > 0) else None
                with torch.autocast("cuda", dtype=torch.float16):
                    pred, ice_new, parts, _, frazil = joint(last2, eta2, ice_prev, ice_cur, parts, frazil, npl.step_inputs(di, k), carry)
                eta2 = torch.cat([eta2[:, 1:], pred[:, 6:7].to(eta2.dtype)], 1)
                last2 = torch.cat([last2[:, 6:], pred[:, :6].float().to(last2.dtype)], 1)
                ice_prev, ice_cur = ice_cur, ice_new
                if LONG and i == 0: q_ = c.at_ocean(pred[:, :7].float())[0].double(); print(f"LONGSTEP {k}: rms z heat salt SST SSS u v eta " + ' '.join(f'{float(v_):.3f}' for v_ in q_.pow(2).mean(1).sqrt()), flush=True)
            z = c.at_ocean(pred[:, :7].float())[0].double()
            out = torch.maximum(lo - z, z - hi) / width                           # ranges beyond its range
            W, vn = data.grid.mask.shape[1], 'heat salt SST SSS u v eta'.split()
            def worst(o):
                v, q = divmod(int(o.argmax()), o.shape[1]); cell = int(data.grid.ocean_cells[q])
                return f"{vn[v]} {float(o.max()):.3g} ranges beyond, cell ({cell // W},{cell % W})"
            if LONG and (i < 5 or (i + 1) % 30 == 0 or not torch.isfinite(z).all()):       # LONG=1: no alarm; does it drift or blow up?
                sm, ss = c.normalisation.state(npl.step_inputs(di, nat.STEPS_PER_DAY - 1)["steps"]); x = z[:6] * ss[0] + sm[0]; em, es = joint.eta_norm.stats(npl.step_inputs(di, nat.STEPS_PER_DAY - 1)["steps"])
                e = z[6] * es[0] + em[0]; sp = x[4:6].norm(dim=0); aw = c.cell_area.double() / c.cell_area.double().sum(); sc = x[1] / (nat.RHO0 * joint.ht); tc = x[0] / (nat.CP0 * nat.RHO0 * joint.ht)
                print(f"LONG run {n_run} day {i + 1}: finite {bool(torch.isfinite(z).all())}; furthest out " + " ".join(f"{n_}:{float(o_.max()):.1f}" for n_, o_ in zip("heat salt SST SSS u v eta".split(), out))
                      + f"; cells > 10 out {int((out > 10).any(0).sum())}, > 3 {int((out > 3).any(0).sum())}; at a cap: speed {int((sp > 0.98 * joint.cfl_speed).sum())}, eta {int((e.abs() > 0.98 * torch.clamp(0.5 * joint.ht, max=fast.ETA_MAX)).sum())}, "
                      f"SST {int((x[2] > tc + fast.SST_ABOVE - 0.2).sum())}, SSS {int((x[3] > sc + fast.SSS_ABOVE - 0.1).sum())}; largest speed {float(sp.max()):.2f} m/s, |eta| {float(e.abs().max()):.2f} m, SSS {float(x[3].max()):.1f}, SST {float(x[2].max()):.1f}; "
                      f"mean SST {float(((x[2] - sm[0, 2]) * aw).sum()):+.2f}, SSS {float(((x[3] - sm[0, 3]) * aw).sum()):+.2f}", flush=True)
            if not torch.isfinite(z).all() or (float(out.max()) > POOL_LIMIT and not LONG):
                if not torch.isfinite(z).all():     # where it was the day before (its non-finite cells: everywhere by then)
                    why = f"non-finite on the day; the day before its worst: {before}"
                else:
                    why = f"ran away ({worst(out)}; the day before: {before})"
                # the days before it (2026-12-18): the training sees the lead-up it fails on, not only every 10th day.
                # Every other day from 2 to POOL_PRE_DAYS days before, marked _pre (training prefers them)
                kept = 0
                for back, (age, date, st) in enumerate(reversed(recent), start=1):
                    if back >= 2 and back % 2 == 0:
                        name = RUN / "pool" / f"d{date}_a{age}_e{epoch}_{n_run}_pre.pt"
                        torch.save(st, str(name) + ".tmp"); os.replace(str(name) + ".tmp", name); kept += 1
                why += f"; {kept} states of the days before kept"
                break
            before = worst(out)
            recent.append((i + 1, int(days[i]) + 1, {"last2": last2.clone(), "eta2": eta2.clone(), "ice_prev": ice_prev.clone(),
                           "ice_cur": ice_cur.clone(), "parts": parts.clone(), "frazil": frazil.clone(), "fast": torch.cat(joint.fast).clone()}))
            del recent[:-POOL_PRE_DAYS]
            if (i + 1) % POOL_EVERY == 0:
                date = int(days[i]) + 1                    # the state at the start of the next day
                torch.save({"last2": last2, "eta2": eta2, "ice_prev": ice_prev, "ice_cur": ice_cur, "parts": parts,
                            "frazil": frazil, "fast": torch.cat(joint.fast)}, RUN / "pool" / f"d{date}_a{i + 1}_e{epoch}_{n_run}.pt.tmp")
                os.replace(RUN / "pool" / f"d{date}_a{i + 1}_e{epoch}_{n_run}.pt.tmp", RUN / "pool" / f"d{date}_a{i + 1}_e{epoch}_{n_run}.pt")
                epoch = weights() or epoch
                states = sorted((RUN / "pool").glob("d*_a*_e*.pt"), key=lambda p: p.stat().st_mtime)
                for p in states[:-POOL_KEEP]:
                    p.unlink(missing_ok=True)
            if time.time() > deadline - 300:
                why = "out of time"; break
        print(f"POOL run {n_run} from {np.datetime64(f'{nat.FIRST_YEAR}-01-01') + np.timedelta64(d0, 'D')}: {i + 1} days, "
              f"{why}; {(time.time() - t0) / 60:.0f} min", flush=True)


def train_main():
    ctx = context()
    rank, world, device = ctx["rank"], ctx["world"], ctx["device"]
    global BATCH_PER_GPU
    BATCH_PER_GPU = BATCH_PER_GPU or GLOBAL_BATCH // world
    RUN.mkdir(parents=True, exist_ok=True)
    grid, normalisation, step, ice, joint, losses, mask, area = ctx["built"]
    import netCDF4
    with netCDF4.Dataset(fast.baro.GRID) as g_:     # the ocean cells' latitude and longitude (the out-of-range patches)
        lat_o, lon_o = (torch.from_numpy(np.ma.filled(g_[k][:], 0).astype(np.float64).ravel()[grid.ocean_cells]) for k in ("geolat_t", "geolon_t"))
    opt = torch.optim.Adam([{"params": step.network.parameters(), "lr": LR_OCEAN},
                            {"params": ice.unet.parameters(), "lr": LR_ICE}])
    scaler = torch.amp.GradScaler("cuda")
    ckpt = RUN / "checkpoint.pt"
    epoch0, updates, best, since = 0, 0, float("inf"), 0
    warm0, day_scale = 0, None
    if ckpt.exists():
        s = torch.load(ckpt, map_location=device, weights_only=False)
        step.network.load_state_dict(s["network"]); ice.unet.load_state_dict(s["ice"])
        if "optimizer" in s:            # v11f: a run restarted from an epoch's snapshot has no optimiser state (Adam starts afresh)
            opt.load_state_dict(s["optimizer"]); scaler.load_state_dict(s["scaler"])
        else:
            warm0 = s["updates"]            # v11g: Adam afresh -> its warm-up again, from here
        epoch0, updates, best, since = s["epoch"], s["updates"], s["best"], s["since"]
        warm0 = s.get("warm0", warm0)
        day_scale = s.get("day_scale")
    elif rank == 0:
        print("starting fresh: random weights, the output layers 0 (the networks start as no change)", flush=True)
    if day_scale is None:
        d = torch.arange(WINDOW, dtype=torch.float64)
        a, b, c_ = DAY_SCALE0
        day_scale = torch.where(d < 9, a + (b - a) * d / 9, b + (c_ - b) * (d - 9) / max(WINDOW - 10, 1))
    day_scale = day_scale.double().to(device)
    same_start(step, ice, world)
    if since >= PATIENCE or epoch0 >= MAX_EPOCHS:
        if rank == 0:
            print(f"training already finished at epoch {epoch0}", flush=True)
            (RUN / "DONE").touch()
        return
    deadline = float(os.environ.get("DEADLINE", "inf"))      # the job's end (unix time): stop cleanly before it
    first_day = nat.year_start_step(TRAIN_YEARS[0]) // nat.STEPS_PER_DAY + nat.MEMORY_DAYS
    last_day = nat.year_start_step(TRAIN_YEARS[1] + 1) // nat.STEPS_PER_DAY        # windows end inside the training years
    v0 = nat.year_start_step(VALID_YEAR) // nat.STEPS_PER_DAY
    n_valid = world * -(-8 // world)        # one window a GPU (7 GPUs a node: 14; 8 windows on 7 GPUs held two windows' days, 17 GB, and ran out of memory)
    vstarts = v0 + 10 + torch.arange(n_valid) * ((366 - 10 - WINDOW) // n_valid)    # windows end inside VALID_YEAR
    # this GPU's share of the window starts, contiguous, and its validation windows: held in its memory
    shares = max(SHARES, world)
    edges = torch.linspace(first_day, last_day - WINDOW, shares + 1).round().long()
    each = shares // world                                           # shares a GPU goes through

    def my_days(epoch):
        k = rank * each + epoch % each
        lo, hi = int(edges[k]), int(edges[k + 1])
        return (lo, hi, *cached(("train", lo, hi), lambda: GpuData(grid, normalisation, device, lo, hi),
                                lambda d: GpuLoader(d, npl.GridTables(grid, device), device)))
    t_load = time.time()
    mine_v = vstarts[rank::world]
    vdata, vloader = cached(("valid", int(mine_v.min()), int(mine_v.max()) + 1),
                            lambda: GpuData(grid, normalisation, device, int(mine_v.min()), int(mine_v.max()) + 1),
                            lambda d: GpuLoader(d, npl.GridTables(grid, device), device))
    params = list(step.network.parameters()) + list(ice.unet.parameters())
    log = RUN / "epochs.csv"
    if rank == 0 and not log.exists():
        log.write_text("epoch,updates,train_ocean,train_ice,valid,valid_ocean,valid_ice,valid_ocean_d1,valid_ocean_d10,"
                       "valid_ocean_d40,valid_ice_d1,valid_ice_d10,valid_ice_d40,best,minutes\n")
    for epoch in range(epoch0, MAX_EPOCHS):
        gen = torch.Generator().manual_seed(7000 + rank + 1000 * epoch)
        t_load = t_load if epoch == epoch0 else time.time()
        data = loader = None
        lo, hi, data, loader = my_days(epoch)
        if rank == 0 and (epoch == epoch0 or each > 1):
            print(f"days on the GPU: {hi - lo} starts, {data.gigabytes():.1f} + {vdata.gigabytes():.1f} GB, loaded in "
                  f"{time.time() - t_load:.0f} s", flush=True)
        t0, tr = time.time(), []
        gen_shared = torch.Generator().manual_seed(9000 + epoch)     # the gradient days: the same on every GPU
        window, n_grad, n_updates, full = stage(epoch)
        if rank == 0:
            print(f"epoch {epoch}: {n_updates} updates on {window}-day windows, {n_grad} gradient days", flush=True)
        n_pool, n_none, n_oor = 0, 0, 0; fast.OOR_LOG.clear()
        terms = torch.zeros(2, 4, device=device, dtype=torch.float64); cells = {}    # [ACCESS start, pool] x [large-error x W_LARGE, wavelet, cells beyond, days]
        for _ in range(n_updates):
            days = torch.randint(lo, hi, (BATCH_PER_GPU,), generator=gen)
            start = None
            if POOL_SHARE > 0 and epoch >= POOL_FROM and float(torch.rand(1, generator=gen)) < POOL_SHARE:
                # states dated in this GPU's own share of days (~100; the pool's ~6 states a share): its truth and
                # forcing already on the GPU. (All 34 years for each GPU, in host memory, filled the node's 245 GB:
                # 7 x ~20 GB, and the run stalled, 2026-12-18)
                pdata, ploader = data, loader
                cand = pool_index(lo, hi, epoch)
                # the days before a blow-up first (2026-12-18): half the pool's picks from those, where this GPU has any
                pre = [x for x in cand if x[0].stem.endswith("_pre")]
                if pre and float(torch.rand(1, generator=gen)) < POOL_PRE_SHARE:
                    cand = pre
                if cand:
                    chosen = [cand[int(q)] for q in torch.randint(len(cand), (BATCH_PER_GPU,), generator=gen)]
                    start, days, n_pool = pool_start(chosen, device), torch.tensor([d for _, d in chosen]), n_pool + 1
                else:
                    n_none += 1
            grad_days = set(torch.randperm(window, generator=gen_shared)[:n_grad].tolist())
            oor_b, win_ = None, window
            if start is None and OOR_SHARE > 0 and epoch >= OOR_FROM and float(torch.rand(1, generator=gen)) < OOR_SHARE:
                oor_b = fast.oor_patches(lat_o, lon_o, mask, step.coupler.to_grid, BATCH_PER_GPU, gen, device)
                win_ = fast.OOR_DAYS; n_oor += 1
            for g, base in zip(opt.param_groups, (LR_OCEAN, LR_ICE)):
                g["lr"] = base * min(1.0, (updates - warm0 + 1) / WARMUP_UPDATES)
            sc_ = day_scale[:window]
            # v11h (2026-12-21): the pool's windows too (x POOL_WEIGHT on top): with 40-day windows v11g pool's gradient went
            # 1 -> 3-10 while v11g bare (no pool windows) stayed at 0.5-1.6
            day_w = (sc_[:10].mean() / sc_).clamp(max=1.0).float() if window > 10 else None      # the short stages as before
            opt.zero_grad(set_to_none=True)
            # each gradient day's backward at its end (fast.window): one day's graph held at a time
            # MICRO_BATCH (few GPUs, e.g. gpu-dev): the GPU's samples in micro-batches, gradients accumulated
            # with the pool, one sample at a time (the same gradient): the pool run ran its GPUs out of memory at the
            # start of an epoch, 3 times in 3 epochs, 2026-12-18
            micro = int(os.environ.get("MICRO_BATCH", "0")) or 1      # always one at a time (2026-12-20): bare took 2 at once and peaked at 59.9 GiB of 64 (v11), over in v11b
            wd, wl = (data, loader) if start is None else (pdata, ploader)
            seen, worst_days = [], []
            parts_ = [fast.window(joint, wd, wl, d.repeat_interleave(T.MEMBERS), win_, grad_days if oor_b is None else set(range(win_)),
                                  losses, mask, area, device, T.MEMBERS,
                                  backward=lambda l, n=len(d), w=(1.0 if start is None else POOL_WEIGHT): scaler.scale(w * l * n / BATCH_PER_GPU).backward(),
                                  start=None if start is None else {k: v[T.MEMBERS * j:T.MEMBERS * (j + len(d))] for k, v in start.items()},
                                  pool=start is not None or oor_b is not None, parts_out=None if oor_b is not None else seen,
                                  cells_out=None if oor_b is not None else worst_days, day_weight=day_w if oor_b is None else None,
                                  oor=None if oor_b is None else oor_b[j:j + len(d)].repeat_interleave(T.MEMBERS, 0))
                      for j, d in zip(range(0, BATCH_PER_GPU, micro), days.split(micro))]
            w_ = torch.tensor([len(d) / BATCH_PER_GPU for d in days.split(micro)], device=device)
            for vals, idx, ez in worst_days:     # per cell (variable x grid cell), [ACCESS start, pool]: days among the 5 worst, largest excess
                for v_, i_, z_ in zip(vals.tolist(), idx.tolist(), ez.tolist()):
                    if v_ > 0:
                        k_ = (int(start is not None), i_); d_ = cells.setdefault(k_, [0, 0.0, 0.0]); d_[0] += 1; d_[1] = max(d_[1], v_); d_[2] = max(d_[2], z_)
            if seen:            # the days before any run-away (a window stops at a non-finite day)
                t_ = torch.stack(seen).double(); t_ = t_[torch.isfinite(t_).all(1)]
                terms[int(start is not None)] += torch.stack([W_LARGE * t_[:, 6].sum(), t_[:, 1].sum(), t_[:, 7].sum(), torch.tensor(float(len(t_)), device=device, dtype=torch.float64)])
            loss = sum(x[0] * w for x, w in zip(parts_, w_))
            every = sum(x[1] * w for x, w in zip(parts_, w_))
            # the typical loss at each lead time: this GPU's days (from ACCESS-OM2, finite), then the GPUs' mean
            v_ = (every[:, 0] + T.ICE_WEIGHT * every[:, 1]).double()
            new_ = day_scale.clone()
            if start is None and oor_b is None:
                ok_ = torch.isfinite(v_)
                new_[:window] = torch.where(ok_, 0.9 * day_scale[:window] + 0.1 * v_.nan_to_num(0.0), day_scale[:window])
            if world > 1:
                dist.all_reduce(new_); new_ = new_ / world
            day_scale = new_
            for p in params:
                if p.grad is None and p.requires_grad:
                    p.grad = torch.zeros_like(p)
            if world > 1:
                # a GPU whose rollout ran away (non-finite gradients) is left out of the mean, rather than every GPU's
                # update lost; with half of them or more so (float16 overflow), the scaler skips the update and lowers its scale
                good = torch.stack([torch.isfinite(p.grad).all() for p in params if p.grad is not None]).all().float()
                n_good = good.clone(); dist.all_reduce(n_good)
                if n_good > world / 2:
                    for p in params:
                        if p.grad is not None:
                            p.grad = p.grad * (world / n_good) if good else torch.zeros_like(p.grad)
                    if rank == 0 and n_good < world:
                        print(f"   {world - int(n_good)} of {world} GPUs left out (non-finite gradients)", flush=True)
                npl.allreduce_gradients(params, world)
            scaler.unscale_(opt)
            if fast.NANCHK and rank == 0 and updates < 20:     # which parameters' gradients are non-finite, and the scale
                names = {**{id(p): "ocean." + n for n, p in step.network.named_parameters()},
                         **{id(p): "ice." + n for n, p in ice.unet.named_parameters()}}
                badp = [names.get(id(p), "?") for p in params if p.grad is not None and not torch.isfinite(p.grad).all()]
                print(f"NANCHK grads: scale {scaler.get_scale():.3g}, {len(badp)} of {len(params)} non-finite: {badp[:6]}", flush=True)
            gn = torch.nn.utils.clip_grad_norm_(params, T.CLIP_NORM)
            # v16f (2026-12-23): any GPU left out (non-finite gradients) also halves the loss scale (floor 1024). Before, the
            # scale fell only when over half the GPUs overflowed, so 1-6 of 14 overflowing every other update left it at 65536
            left_ = world > 1 and int(n_good) < world
            s_ = scaler.get_scale(); scaler.step(opt); scaler.update(max(s_ / 2, 1024.0) if left_ else None)
            if left_ and rank == 0: print(f"   loss scale {s_:.0f} -> {scaler.get_scale():.0f}", flush=True)
            updates += 1
            if oor_b is None: tr.append(every.nanmean(0))       # v16: the out-of-range windows' own loss is reported apart (OOR)
            if rank == 0:
                print(f"epoch {epoch} update {updates}{' OOR' if oor_b is not None else ''} loss {loss.item():.4f} ocean {every[:, 0].mean():.4f} "
                      f"ice {every[:, 1].mean():.4f} gn {gn.item():.2f} {time.time() - t0:.0f} s", flush=True)
        tr = torch.stack(tr).nanmean(0).nan_to_num(0.0)
        if world > 1:
            dist.all_reduce(terms)
        if rank == 0:
            say = lambda t: (f"large-error x {W_LARGE:g} {float(t[0] / t[3]):.4f}, wavelet {float(t[1] / t[3]):.4f}, cells beyond their range "
                             f"{float(t[2] / t[3]):.1f} a day ({int(t[3])} days)" if t[3] > 0 else "none")
            print(f"PUSH epoch {epoch + 1}: windows from ACCESS-OM2: {say(terms[0])} | from the pool: {say(terms[1])}", flush=True)
        # per cell, over every GPU: the cells most often among a day's 5 furthest beyond their range, how far, and the
        # large-error loss's push on the cell's daily mean there: d(W_LARGE x loss)/dz = W_LARGE 2 min(x, KNEE) / (cells x 7 x samples)
        allc = [None] * world
        if world > 1:
            dist.all_gather_object(allc, cells)
        else:
            allc = [cells]
        if rank == 0:
            H_, W_ = grid.mask.shape; n_ = float(mask.sum()) * 7 * T.MEMBERS
            for src, name in ((1, "pool"), (0, "ACCESS")):
                tot = {}
                for cc in allc:
                    for (s_, i_), (nd, mx, mz) in cc.items():
                        if s_ == src:
                            t_ = tot.setdefault(i_, [0, 0.0, 0.0]); t_[0] += nd; t_[1] = max(t_[1], mx); t_[2] = max(t_[2], mz)
                top = sorted(tot.items(), key=lambda kv: -kv[1][0])[:8]
                vn = "heat salt SST SSS u v eta".split()
                print(f"CELLS epoch {epoch + 1} {name} windows: " + "; ".join(
                    f"{vn[i_ // (H_ * W_)]} ({i_ % (H_ * W_) // W_},{i_ % W_}) {nd} days, up to {mx:.2g} ranges, push {W_LARGE * 2 * min(mz, fast.LargeErrorLoss.KNEE) / n_:.2e}"
                    for i_, (nd, mx, mz) in top) if top else "none", flush=True)
        if OOR_SHARE > 0 and epoch >= OOR_FROM:
            o_ = torch.tensor([n_oor, len(fast.OOR_LOG), sum(fast.OOR_LOG), sum(x > 0 for x in fast.OOR_LOG)], device=device, dtype=torch.float64)
            if world > 1: dist.all_reduce(o_)
            if rank == 0:
                print(f"OOR epoch {epoch + 1}: {int(o_[0])} GPU-updates out of range, {int(o_[1])} days; mean term {float(o_[2] / max(o_[3].new_tensor(1.0), o_[1])):.4f} "
                      f"(x {fast.OOR_WEIGHT}); days whose excess shrank slower than ACCESS-OM2's rate {int(o_[3])}", flush=True)
        if POOL_SHARE > 0 and epoch >= POOL_FROM:
            counts = torch.tensor([n_pool, n_none], device=device, dtype=torch.float64)
            if world > 1:
                dist.all_reduce(counts)
            if rank == 0:
                print(f"POOL epoch {epoch + 1}: {int(counts[0])} GPU-updates from the pool, {int(counts[1])} found no state in their days; "
                      f"{len(list((RUN / 'pool').glob('d*_a*_e*.pt')))} states", flush=True)
        if rank == 0 and epoch == epoch0:
            print(f"GPU memory peak {torch.cuda.max_memory_allocated(device) / 2**30:.1f} GiB", flush=True)
        if MEMTEST:
            return
        with torch.no_grad():
            mine, seen, terms = vstarts[rank::world], [], []
            vd = torch.stack([fast.window(joint, vdata, vloader, mine[i:i + 1].repeat_interleave(T.MEMBERS), WINDOW, set(),
                                       losses, mask, area, device, T.MEMBERS, watch=(seen.append({}) or seen[-1]),
                                       parts_out=(terms.append([]) or terms[-1]))[1]
                              for i in range(len(mine))]).mean(0)
            watch_report(seen, world, rank, device, epoch + 1)
            terms = torch.stack([torch.stack(x + [torch.full((8,), float("nan"), device=device)] * (WINDOW - len(x))) for x in terms]).mean(0)      # (days, 6)
        days_ok = torch.isfinite(vd).all(1).float().sum()                # the days this GPU's window stayed finite
        lasted = [torch.zeros_like(days_ok) for _ in range(world)]
        if world > 1:
            dist.all_gather(lasted, days_ok)
            dist.all_reduce(vd); vd /= world; dist.all_reduce(tr); tr /= world; dist.all_reduce(terms); terms /= world
        else:
            lasted = [days_ok]
        if rank == 0:
            print(f"validation windows finite for (days): {' '.join(str(int(x)) for x in lasted)}", flush=True)
        valid = float(vd.mean(0).sum())                                   # ocean + ice: the training objective
        improved = valid < best
        best, since = (valid, 0) if improved else (best, since + 1)
        since = since if full else 0        # no early stop before the full-length windows
        health(step, ice, world, rank, epoch + 1)
        if rank == 0:
            d = lambda i: vd[min(i, len(vd) - 1)]
            row = [epoch + 1, updates, tr[0], tr[1], valid, vd[:, 0].mean(), vd[:, 1].mean(), d(0)[0], d(9)[0], d(39)[0],
                   d(0)[1], d(9)[1], d(39)[1], int(improved), (time.time() - t0) / 60]
            with open(log, "a") as f:
                f.write(",".join(f"{float(x):.5g}" for x in row) + "\n")
            print(f"VALID epoch {epoch + 1}: {valid:.4f}{' best' if improved else f' (no gain for {since})'}; ocean "
                  f"{row[5]:.4f} (d1 {row[7]:.4f} d10 {row[8]:.4f} d40 {row[9]:.4f}); ice {row[6]:.4f} (d1 {row[10]:.4f} "
                  f"d10 {row[11]:.4f} d40 {row[12]:.4f}); {row[14]:.1f} min", flush=True)
            # each term by itself, and v5's own score (CRPS + 2 x the global spectral loss), to set beside v5's epochs
            z = terms.cpu(); v5 = torch.stack([z[:, 0] + 2 * z[:, 2], z[:, 3] + 2 * z[:, 5]], 1)
            for i in (0, 9, 39):
                print(f"TERMS epoch {epoch + 1} day {i + 1}: ocean CRPS {z[i, 0]:.4f} wavelet {z[i, 1]:.4f} old global x2 {2 * z[i, 2]:.4f}; ice CRPS {z[i, 3]:.4f} wavelet {z[i, 4]:.4f} old global x2 {2 * z[i, 5]:.4f}; scored as v5: ocean {v5[i, 0]:.4f} ice {v5[i, 1]:.4f}", flush=True)
            print(f"LARGE epoch {epoch + 1}: large-error loss (weight 1) / cells beyond their spread: " + "; ".join(f"day {i + 1} {z[i, 6]:.5f} / {z[i, 7]:.0f}" for i in (0, 9, 19, 29, 39)) + f"; trained at weight {W_LARGE:g}", flush=True)
            print(f"ASV5 epoch {epoch + 1}: {float(v5.mean(0).sum()):.4f}; ocean {float(v5[:, 0].mean()):.4f} ice {float(v5[:, 1].mean()):.4f}", flush=True)
            weights = {"network": step.network.state_dict(), "ice": ice.unet.state_dict(), "epoch": epoch + 1}
            # every epoch's weights kept, to start free runs from (two runs compared at the same epoch)
            (RUN / "snapshots").mkdir(exist_ok=True); torch.save(weights, RUN / "snapshots" / "next.tmp"); os.replace(RUN / "snapshots" / "next.tmp", RUN / "snapshots" / f"epoch_{epoch + 1:03d}.pt")   # whole: the pool reads them
            if improved:
                torch.save(weights, str(RUN / "best.pt") + ".tmp"); os.replace(str(RUN / "best.pt") + ".tmp", RUN / "best.pt")
            torch.save({**weights, "optimizer": opt.state_dict(), "scaler": scaler.state_dict(), "updates": updates,
                        "best": best, "since": since, "warm0": warm0, "day_scale": day_scale.cpu()}, str(ckpt) + ".tmp")
            # v11g: each epoch's optimiser too, so a run can restart from any epoch without Adam afresh
            (RUN / "optstate").mkdir(exist_ok=True)
            torch.save({"optimizer": opt.state_dict(), "scaler": scaler.state_dict(), "updates": updates, "warm0": warm0,
                        "day_scale": day_scale.cpu()}, RUN / "optstate" / "next.tmp")
            os.replace(RUN / "optstate" / "next.tmp", RUN / "optstate" / f"epoch_{epoch + 1:03d}.pt")
            os.replace(str(ckpt) + ".tmp", ckpt)
        if (RUN / "HANDOFF").exists():      # another allocation takes the run over (e.g. 16 nodes): stop here,
            if rank == 0:                   # checkpointed; it resumes from RUN/checkpoint.pt
                print(f"HANDOFF after epoch {epoch + 1}: stopping for the next allocation", flush=True)
            break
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


def hotspot_smoother(c, ocean_cells, box, device):
    """a diagnostic, not part of the model (2026-12-18): what breaks next once a free run's first hot spot is held down?
    Inside box = "lat0,lat1,lon0,lon1" (tapered over 1.5 and 5 degrees) the currents' and sea level's departures from
    their seasonal mean are averaged over 3 x 3 cells after every step, land counting as no current."""
    import netCDF4
    la0, la1, lo0, lo1 = (float(x) for x in box.split(","))
    with netCDF4.Dataset(ROOT / "rerun_step" / "output000" / "ocean" / "ocean_grid.nc") as g:
        lat, lon = (torch.as_tensor(np.ma.filled(g[k][:], np.nan).astype("f4").ravel()[ocean_cells], device=device)
                    for k in ("geolat_t", "geolon_t"))
    ramp = lambda x, a, b, w: (torch.minimum(x - a, b - x) / w).clamp(0, 1)
    weight = ramp(lat, la0, la1, 1.5) * ramp(lon % 360, lo0, lo1, 5.0)
    wet = torch.load(Path(fast.__file__).parent / "vbound" / "velocity_stats_u.pt", weights_only=False)["umask"].float().to(device)
    grid = lambda x: c.to_grid(x[None, None])
    w, um, tm = grid(weight), grid(wet), grid(torch.ones_like(weight))
    print(f"SMOOTHING {box}: {int((weight > 0).sum())} cells, {int((weight == 1).sum())} in full", flush=True)
    F = torch.nn.functional
    mean3 = lambda x: F.avg_pool2d(F.pad(F.pad(x, (1, 1, 0, 0), "circular"), (0, 0, 1, 1), "replicate"), 3, 1)

    def smooth(pred, steps):
        std = c.to_grid(c.normalisation.state(steps)[1][:, 4:6].float())
        x = pred[:, 4:6].float() * std * um
        uv = torch.where(um > 0, (x + w * (mean3(x) - x)) / std.clamp(min=1e-12), pred[:, 4:6].float())
        e = pred[:, 6:7].float()
        eta = torch.where(tm > 0, e + w * (mean3(e * tm) / mean3(tm).clamp(min=1e-6) - e), e)
        inside = w > 0              # everywhere else the prediction stays exactly as it was
        return torch.cat([pred[:, :4], torch.where(inside, uv, pred[:, 4:6].float()).to(pred.dtype),
                          torch.where(inside, eta, e).to(pred.dtype), pred[:, 7:]], 1)
    return smooth


@torch.no_grad()
def free_run(joint, data, loader, device, forcing_days, label, truth=True):
    """one free run from ACCESS-OM2's state at the start of forcing_days[0], driven by the forcing of forcing_days in
    order. Daily rows: hemispheric ice area / volume (emulator, and CICE where truth), global and Ross / Weddell shelf
    column heat (emulator, and ACCESS-OM2 where truth); monthly-mean maps (C, N) float32 (column heat, J/m2, overflows float16) of the ocean's 6 fields
    (heat, salt, SST, SSS, u, v), the emulator's ice area fraction, ice volume and snow volume (summed over the 5
    categories, daily means), and where truth CICE's same three. -> saved to RUN/free_<label>.pt as it goes."""
    c = joint.step.coupler
    d0 = forcing_days[:1]
    last2 = data.true_start(d0, c.to_grid).last2
    l2, frazil, parts = data.ice_start(d0, device)
    ice_prev, ice_cur = l2[:, :18], l2[:, 18:]
    eta2 = data.eta_start(d0, c.to_grid)
    joint.fast = data.fast_start(d0, device)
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
    kind = label.split("_")[0].upper()             # FREE_FROM_TEST / FREE_FROM_CONTROL, SMOOTH_TEST / SMOOTH_CONTROL: for that run only
    first, frm = 0, os.environ.get(f"FREE_FROM_{kind}") or os.environ.get("FREE_FROM")
    box = os.environ.get(f"SMOOTH_{kind}")
    smooth = hotspot_smoother(c, g.ocean_cells, box, device) if box else None
    if frm:
        snaps = sorted((q for q in RUN.glob(f"state_{label}_*.pt") if q.stem.rsplit("_", 1)[0] == f"state_{label}"), key=lambda q: int(q.stem.rsplit("_", 1)[1]))
        snap = snaps[-1] if frm == "last" else RUN / f"state_{label}_{int(frm)}.pt"
        st = torch.load(snap, map_location=device, weights_only=False)
        (first, last2, ice_prev, ice_cur, parts, frazil, rows, monthly, msum, mcount, month) = (
            st[k] for k in ("day", "last2", "ice_prev", "ice_cur", "parts", "frazil", "rows", "monthly", "msum",
                            "mcount", "month"))
        torch.cuda.set_rng_state(st["rng"].cpu(), device)
        eta2, joint.fast = st["eta2"], st["fast"]
        print(f"FREE {label} carries on from day {first} ({snap.name})", flush=True)
    stop = int(os.environ.get("STOP_DAY", 0))        # STOP_DAY=n: only the first n days, the last 20 of them saved as after a blow-up
    if stop:
        forcing_days = forcing_days[:stop]
    loader.request(forcing_days[first:first + 1])
    t0 = time.time()
    for i in range(first, len(forcing_days)):
        di = loader.get()
        if i + 1 < len(forcing_days):
            loader.request(forcing_days[i + 1:i + 2])
        acc, ice_acc = 0.0, 0.0
        # the previous step's normalisation carried on (fast.FastJoint), except across a jump in the forcing's calendar
        # (the control's repeat) and at the first step
        follows = i > first and int(forcing_days[i]) == int(forcing_days[i - 1]) + 1
        for k in range(nat.STEPS_PER_DAY):
            inputs = npl.step_inputs(di, k)
            carry = joint.carry if (k > 0 or follows) else None
            with torch.autocast("cuda", dtype=torch.float16):
                pred, ice_new, parts, _, frazil = joint(last2, eta2, ice_prev, ice_cur, parts, frazil, inputs, carry)
            if smooth:
                pred = smooth(pred, inputs["steps"])
            eta2 = torch.cat([eta2[:, 1:], pred[:, 6:7].to(eta2.dtype)], 1)
            pred = pred[:, :6].float()
            acc = acc + c.physical(c.at_ocean(pred).double(), inputs["steps"])
            ice_acc = ice_acc + ice_new.float()
            last2 = torch.cat([last2[:, 6:], pred.to(last2.dtype)], 1)
            ice_prev, ice_cur = ice_cur, ice_new
        oc = (acc / nat.STEPS_PER_DAY)[0]
        ice_day = (ice_acc / nat.STEPS_PER_DAY)[0]                 # daily means, as CICE's ice_truth
        ea, ev, es = ice_day[icep.A].sum(0), ice_day[icep.V].sum(0), ice_day[icep.S].sum(0)
        ti = di["ice_truth"][0]
        hemi = lambda x: [float((x * area * (lat > 0)).sum() / 1e12), float((x * area * (lat < 0)).sum() / 1e12)]
        row = {"day": int(forcing_days[i]), "area": hemi(ea), "volume": hemi(ev),
               "heat": {r: heat(oc, m) for r, m in regions.items()}}
        if truth:
            mean, std = fast.CLIM[0].state(inputs["steps"][:1] - nat.STEPS_PER_DAY // 2)     # v20a: the truth's z is CLIM's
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
            torch.save({"day": i + 1, "last2": last2, "ice_prev": ice_prev, "ice_cur": ice_cur, "parts": parts, "eta2": eta2, "fast": joint.fast,
                        "frazil": frazil, "rows": rows, "monthly": monthly, "msum": msum, "mcount": mcount,
                        "month": month, "rng": torch.cuda.get_rng_state(device)}, RUN / f"state_{label}_{i + 1}.pt")
            mine = [q for q in RUN.glob(f"state_{label}_*.pt") if q.stem.rsplit("_", 1)[0] == f"state_{label}"]
            for old in sorted(mine, key=lambda q: int(q.stem.rsplit("_", 1)[1]))[:-3]:
                old.unlink()
        if stop and i == len(forcing_days) - 1:
            torch.save(recent, RUN / f"diag_{label}.pt")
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
    torch.cuda.set_per_process_memory_fraction(0.19, device)      # 12 GB: beside a training run, it is this one that fails, not the training
    grid, normalisation, step, ice, joint, *_ = build(device)
    s = torch.load(RUN / "best.pt", map_location=device, weights_only=False)
    step.network.load_state_dict(s["network"]); ice.unet.load_state_dict(s["ice"])
    # the free runs' noise: SEED=k gives the k-th realisation (labels test_s<k>, control_s<k>); unset, torch's default
    # seed (every evaluation the same realisation)
    seed = os.environ.get("SEED")
    tag = (f"_s{seed}" if seed else "")
    if seed:
        torch.manual_seed(int(seed))
    if os.environ.get("WINDOWS_OF"):      # the windows of epoch WINDOWS_OF's last update (8 GPUs, 2 each), run again: each its own diag_win<start day>.pt
        e = int(os.environ["WINDOWS_OF"]) - 1
        first_day = nat.year_start_step(TRAIN_YEARS[0]) // nat.STEPS_PER_DAY + nat.MEMORY_DAYS
        last_day = nat.year_start_step(TRAIN_YEARS[1] + 1) // nat.STEPS_PER_DAY
        edges = torch.linspace(first_day, last_day - WINDOW, SHARES + 1).round().long()
        _, _, n_updates, _ = stage(e)
        starts = []
        for r in range(8):              # as train(): GPU r's share of the start days and its own generator
            each = SHARES // 8; k = r * each + e % each
            gen = torch.Generator().manual_seed(7000 + r + 1000 * e)
            for _ in range(n_updates):
                days = torch.randint(int(edges[k]), int(edges[k + 1]), (2,), generator=gen)
            starts += days.tolist()
        for a in starts[rank::world]:
            date = np.datetime64(f"{nat.FIRST_YEAR}-01-01") + np.timedelta64(a, "D"); y = int(str(date)[:4])
            print(f"WINDOW start {date} (day {a})", flush=True)
            data = Data(range(max(y - 1, TRAIN_YEARS[0]), y + 2 if str(date)[5:] > "11-15" else y + 1), grid, normalisation, device)
            free_run(joint, data, T.JointLoader(data, npl.GridTables(grid, device), device), device,
                     torch.arange(a, a + WINDOW), f"win{a}", truth=False)
        return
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
    {"eval": eval_main, "pool": pool_main}.get(os.environ.get("MODE"), train_main)()
