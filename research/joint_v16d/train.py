"""
The joint MOM5+CICE emulator pilot: the strict pilot (native_pool, STAGES[:3], ocean network from its epoch 59) with
the sea ice emulated instead of prescribed (the ice network from research/ice/pilot.py), both stepped every 5400 s in
one step function, exchanging what MOM5 and CICE exchange, with ACCESS-OM2's timing:

  step s:  ice    (state at the end of s-2, s-1; JRA55-do record of s; the ocean's SST, SSS, u, v at the end of s-1 and
                  its freeze/melt potential: the emulator's own frazil of s-1 where positive, else MOM's melt potential
                  (Tf - SST) cp m1 / dt capped at -200 W/m2 (research/coupling/frzmlt.py))  -> ice at the end of s and
                  its to-ocean fluxes of s (fresh, fsalt, fhocn, fswthru, strocn x, y)
           ocean  coupled flux (research/joint/prep.py):
                    (v2, prep2.py: B on JRA55-do's record of s-1 and the state at the end of s-2, as CICE computes it;
                    v3: the merged stress (1 - a) B - a strocnT as CICE sends it, to_ugrid on alternate steps, then MOM's
                    u-cells and our u -> t: stress_grid.cice_ops, 0.18% of MOM's tau; prep3.py)
                    heat = rest_noice + (1 - a)(B_heat + rlds + rsds (1 - alb)) + fhocn + fswthru + frazil(s-1)
                           (rlds, rsds, prra, prsn of s-1's record: CICE's open-water fluxes of s-1)
                    fw   = rest_noice + (1 - a)(B_fw + prra + prsn) + fresh
                    tau  = rest_noice + (1 - a) B_tau - a strocn
                    salt = rest_noice + R(SSS) + 1000 fsalt
                  a and the ice terms the ice emulator's of s-1 (MOM gets CICE's a step late); B the open-ocean bulk
                  formulae on the ocean emulator's state (as NativeCoupler), R MOM's restoring
                  -> ocean at the end of s, and frazil(s): the heat the step's freezing-point floor on SST removed
                  (MOM turns it into frazil; it goes into the column and to the ice at s+1)
Loss: native_pool's (daily means, MSE + spectral) on the ocean, plus ICE_WEIGHT x the ice pilot's (daily means of
the ice state, its to-ocean fluxes and its thermodynamic/dynamic split, in std units, area-weighted).
Not carried over from native_pool: the pool (STAGES[:3] never uses it), the drift and growth losses.

    srun ... python -u train.py          (SMOKE=1 for a short run)
"""
import inspect
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint as recompute_in_backward

sys.path.insert(0, os.environ.get("OM2_SRC", "/software/projects/pawsey0364/txs156/OM2-emulator/src"))
sys.path.insert(0, os.path.join(os.environ.get("OM2_RESEARCH", os.path.join(os.environ.get("OM2_ROOT", "/scratch/pawsey0364/txs156/OM2-emulator"), "research")), "ice"))
from Experiment import native as nat                                  # noqa: E402
from Experiment import native_pool as npl                             # noqa: E402
import stress_grid                                                     # noqa: E402
import pilot as icep                                                   # noqa: E402

ROOT = Path(os.environ.get("OM2_ROOT", "/scratch/pawsey0364/txs156/OM2-emulator"))
ICE = Path(os.environ.get("JOINT_DATA", ROOT / "ice"))
RUN = ROOT / "native" / os.environ.get("JOINT_RUN", "joint_pilot")
OCEAN_START = ROOT / "native" / "strict_pilot" / "epoch59.pt"
ICE_START = ROOT / "ice" / "pilot" / "checkpoint.pt"
TRAIN_YEARS, VALID_YEAR = (1970, 1980), 1981
SCHEDULE = [(5, 5, 8), (15, 5, 8), (40, 10, 14)]    # (window days, gradient days, epochs): STAGES[:3], fixed lengths
BATCHES_PER_EPOCH = 30
BATCH_PER_GPU = 4
LR_OCEAN, LR_ICE = 1e-4, 1e-4
WARMUP_UPDATES = 50
CLIP_NORM = 1.0
ICE_WEIGHT = 1.0
MELT_CAP = -200.0                                   # W/m2, input_ice.nml meltlimit
FREE_DAYS = 365
SMOKE = os.environ.get("SMOKE") == "1"
if SMOKE:
    SCHEDULE, BATCHES_PER_EPOCH, BATCH_PER_GPU, FREE_DAYS = [(2, 2, 1), (5, 2, 1)], int(os.environ.get("SMOKE_BATCHES", 2)), 2, 20
    RUN = ROOT / "native" / os.environ.get("JOINT_RUN", "joint_smoke")

# ---------------------------------------------------------------------------------------------------------
# The ocean step, returning the frazil heat its freezing-point floor makes
# ---------------------------------------------------------------------------------------------------------
_src = inspect.getsource(nat.NativeStep.forward)
_floor = "sst = torch.maximum(sst, FREEZING_SLOPE * sss)"
assert _src.count(_floor) == 1
_src = _src.replace(_floor, "self.frazil = (torch.relu(FREEZING_SLOPE * sss - sst) * CP0 * self.top_mass\n"
                            "                       / STEP_SECONDS)                      # W/m2, into the ocean\n"
                            "        " + _floor)
_src = "\n".join(l[4:] if l.startswith("    ") else l for l in _src.split("\n"))
_ns = {}
exec(compile(_src, "<JointStep.forward>", "exec"), nat.__dict__, _ns)


class JointStep(nat.NativeStep):
    forward = _ns["forward"]


# ---------------------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------------------
class JointData(npl.TrainData):
    """native_pool's TrainData, plus each year's joint_YYYY.pt (rest_noice, the ice's daily targets and starts) and
    atm_YYYY.pt (the 9 JRA55-do fields CICE gets, every 3-hourly record)"""

    def __init__(self, years, grid, normalisation, device):
        super().__init__(years, grid, normalisation, device)
        self.joint = {y: torch.load(ICE / f"joint3_{y}.pt", weights_only=False, mmap=True) for y in years}
        self.atm9 = {y: torch.load(ICE / f"atm_{y}.pt", weights_only=False, mmap=True)["records"] for y in years}

    def day_host(self, days):
        """Each distinct day read once (the ensemble's members repeat their days), and its rest from joint3's
        rest_noice only (TrainData.day_host's rest, from train_YYYY.pt, was read and then overwritten): the reads from
        the memory-mapped files are what bound a training update"""
        days = torch.as_tensor(days)
        unique, inverse = torch.unique(days, return_inverse=True)
        if len(unique) < len(days):
            one = self.day_host(unique)
            return {k: (v[inverse].pin_memory() if k != "days" else days) for k, v in one.items()}
        B, S, N = len(days), nat.STEPS_PER_DAY, self.grid.weather.shape[-1]
        rest = torch.empty(B, S, 5, N, dtype=torch.float32).pin_memory()
        aice = torch.empty(B, S, N, dtype=torch.float16).pin_memory()
        records = torch.empty(B, 5, S // 2, N, dtype=torch.float16).pin_memory()
        first = days * S
        month = torch.searchsorted(self.grid.month_starts, first.contiguous(), right=True) - 1
        for b, d in enumerate(days.tolist()):
            data, k = self._where_day(d)
            aice[b] = data["aice"][k * S:(k + 1) * S]
            r0 = int(first[b] - self.grid.month_starts[month[b]]) // 2
            records[b] = self.grid.weather[int(month[b]), :, r0:r0 + S // 2]
        out = {"days": days, "rest": rest, "aice": aice, "records": records}
        atm = torch.empty(B, S // 2 + 1, 9, N, dtype=torch.float16).pin_memory()     # the day's 8 records and the one before
        truth = torch.empty(B, 28, N, dtype=torch.float32).pin_memory()
        for b, d in enumerate(torch.as_tensor(days).tolist()):
            y = int(nat.step_year(np.array([d * S]))[0])
            k = d - nat.year_start_step(y) // S
            out["rest"][b] = self.joint[y]["rest_noice"][k * S:(k + 1) * S]
            atm[b, 1:] = self.atm9[y][k * S // 2:(k + 1) * S // 2]
            if k > 0:
                atm[b, 0] = self.atm9[y][k * S // 2 - 1]
            else:
                atm[b, 0] = self.atm9[y - 1][-1] if (y - 1) in self.atm9 else self.atm9[y][0]
            truth[b] = self.joint[y]["ice_daily"][k]
        out["atm9"], out["ice_truth"] = atm, truth
        # the weather cache's record of the step before the day (the bulk formulae of the day's first step use it)
        out["records_before"] = nat.step_records(self.grid.weather, self.grid.month_starts,
                                                 torch.as_tensor(days) * S - 1).pin_memory()
        return out

    def ice_start(self, days, device):
        """the ice at the end of the last two steps before each day, physical (B, 36, N); the frazil heat and the ice's
        to-ocean fluxes of the step before (B, N), (B, 6, N)"""
        last2, fz, parts = [], [], []
        for d in torch.as_tensor(days).tolist():
            y = int(nat.step_year(np.array([(d - 1) * nat.STEPS_PER_DAY]))[0])
            k = d - 1 - nat.year_start_step(y) // nat.STEPS_PER_DAY
            j = self.joint[y]
            last2.append(j["ice_last2"][k]); fz.append(j["frazil_last"][k]); parts.append(j["ice_parts_last"][k])
        f = lambda x: torch.stack(x).to(device).float()
        return f(last2), f(fz), f(parts)


class JointLoader(npl.DayLoader):
    def get(self):
        out, ready = self.pending.result()
        self.pending = None
        current = torch.cuda.current_stream(self.device)
        current.wait_event(ready)
        for v in out.values():
            v.record_stream(current)
        return self.finish(out)

    def finish(self, out):
        """the step inputs of a day's loaded arrays (on the GPU)"""
        S = nat.STEPS_PER_DAY
        steps = out["days"][:, None] * S + torch.arange(S, device=self.device)
        idx = torch.arange(S, device=self.device) // 2
        records = out["records"][:, :, idx].permute(0, 2, 1, 3)
        both = torch.cat([out["records_before"][:, :, None], out["records"]], 2)          # (B, 5, 9, N)
        records_prev = both[:, :, 1 + (torch.arange(S, device=self.device) - 1) // 2].permute(0, 2, 1, 3)
        return {"steps": steps, "records": records, "records_prev": records_prev, "rest": out["rest"], "aice": out["aice"],
                "top_cell_mass": self.tables.top_mass(steps), "restoring_target": self.tables.restoring_target(steps),
                "atm9": out["atm9"][:, 1 + idx], "atm9_prev": out["atm9"][:, 1 + (torch.arange(S, device=self.device) - 1) // 2],
                "ice_truth": out["ice_truth"]}


# ---------------------------------------------------------------------------------------------------------
# The joint step
# ---------------------------------------------------------------------------------------------------------
class Joint(torch.nn.Module):
    def __init__(self, step, ice, grid, device):
        super().__init__()
        self.step, self.ice = step, ice
        c = step.coupler
        lat = torch.from_numpy(np.broadcast_to(grid.latitude[:, None], grid.mask.shape).ravel()[grid.ocean_cells].copy())
        self.register_buffer("alb", (0.069 - 0.011 * torch.cos(2 * torch.deg2rad(lat))).float().to(device))
        import netCDF4 as nc        # CICE's t- and u-cell areas, for its to_ugrid
        with nc.Dataset(ROOT / "rerun_step" / "output000" / "ice" / "OUTPUT" / "iceh_inst.1970-01.nc") as d:
            tarea, uarea = np.asarray(d["tarea"][:], float), np.asarray(d["uarea"][:], float)
        # CICE -> MOM -> our ingest, for the merged t-cell stress, by the step's parity (stress_grid.cice_ops)
        self.stress_ops = tuple(m.to(device) for m in stress_grid.cice_ops(grid.ocean_cells, grid.mask, tarea, uarea))
        years = np.arange(1969, 2021)
        self.register_buffer("year_starts", torch.tensor([nat.year_start_step(int(y)) for y in years], device=device))

    def step_in_year(self, steps):
        i = torch.searchsorted(self.year_starts, steps.contiguous(), right=True) - 1
        return steps - self.year_starts[i]

    def forward(self, last2, blocks, ice_prev, ice_cur, parts_prev, frazil_prev, inputs):
        """one 5400 s step of both: -> ocean z (B, 6, H, W), ice (B, 18, N), the ice's to-ocean fluxes and split of the
        step, the step's frazil (B, N)"""
        c, steps = self.step.coupler, inputs["steps"]
        ocean = c.physical(c.at_ocean(last2[:, -6:]).double(), steps, -1).float()        # (B, 6, N) end of s-1
        sst, sss, u, v = ocean[:, 2], ocean[:, 3], ocean[:, 4], ocean[:, 5]
        m1 = inputs["top_cell_mass"].float()
        melt = ((nat.FREEZING_SLOPE * sss - sst) * nat.CP0 * m1 / nat.STEP_SECONDS).clamp(min=MELT_CAP)
        frzmlt = torch.where(frazil_prev > 0, frazil_prev, torch.minimum(melt, torch.zeros_like(melt)))
        slope = self.ice.ocean_mean[5:7][None, :, None].expand(len(sst), 2, sst.shape[-1])  # not carried: z = 0
        partner = torch.cat([torch.stack([sst, sss, u, v, frzmlt], 1), slope], 1)
        atm = inputs["atm9"].float()
        with torch.autocast("cuda", enabled=False):
            ice_new, ice_flux, split = self.ice(ice_prev.float(), ice_cur.float(), atm, partner.float(),
                                                self.step_in_year(inputs["steps"]))
        # the coupled flux of step s, from the ice of s-1
        a = ice_cur[:, icep.A].sum(1).clamp(0, 1).float()
        surface = ocean[:, nat.SURFACE_FOR_COUPLER]
        # CICE's open-water bulk formulae of its step s-1: on JRA55-do's record of s-1 and the ocean MOM sent it, the
        # state at the end of s-2 (research/coupling/stress_test2.py, prep2.py)
        ocean2 = c.physical(c.at_ocean(last2[:, :6]).double(), steps, -2).float()       # end of s-2
        s2 = ocean2[:, nat.SURFACE_FOR_COUPLER]
        bulk = nat.native_open_ocean_fluxes(inputs["records_prev"], 1.0 - a,
                                            torch.stack([s2[:, 0] + 273.15, s2[:, 1], s2[:, 2]], 1))
        restoring = nat.restoring_salt_flux(surface[:, 3], inputs["restoring_target"].float(), m1, c.cell_area)
        prev = inputs["atm9_prev"].float()          # CICE's open-water radiation and rain/snow at s: from s-1's record
        rad = prev[:, 6] + prev[:, 5] * (1 - self.alb)
        pre = (prev[:, 7] + prev[:, 8]) / 86400.0
        p = parts_prev.float()
        with torch.autocast("cuda", enabled=False):                          # the merged stress, as MOM's data has it
            # p[:, 4:6]: aice strocnT, CICE's t-cell ice-ocean stress x its ice fraction, as the ice network predicts it
            tau = stress_grid.cice_stress(self.stress_ops, inputs["steps"],
                                          torch.stack([bulk[:, 2] - p[:, 4], bulk[:, 3] - p[:, 5]], 1).float())
        add = torch.stack([bulk[:, 0] + (1 - a) * rad + p[:, 2] + p[:, 3] + frazil_prev,
                           bulk[:, 1] + (1 - a) * pre + p[:, 0],
                           tau[:, 0], tau[:, 1],
                           restoring + 1000.0 * p[:, 1]], 1)
        fluxes = inputs["rest"].float() + add
        forcing = c.to_grid(((fluxes - c.normalisation.flux(steps)) / c.normalisation.flux_scale[None, :, None]).float())
        # no memory (joint_nomem, 2026-12-15): the block means are the latest state, so they carry nothing
        prior = torch.cat([last2[:, 6:], last2[:, 6:], last2], dim=1)
        self.step.top_mass = m1.double()
        pred = self.step(prior, forcing, steps, fluxes, a)
        return pred, ice_new, ice_flux, split, self.step.frazil.float()


NOISE_CHANNELS = 4      # the CRPS ensemble: fresh N(0, 1) inputs to each network at every step, after its others
MEMBERS = 2             # members per sample in training and validation (fair CRPS); the free runs roll out 1 each


class Noisy(nn.Module):
    """unet(x, mask) with NOISE_CHANNELS of fresh N(0, 1) noise appended to x, so each call samples a next state
    (models.ForwardEmulator's noise, for the native ocean and the ice networks). In a recomputed segment the noise is
    drawn again from the restored RNG state (checkpoint's preserve_rng_state), so it matches the forward pass."""

    def __init__(self, unet):
        super().__init__()
        self.unet = unet

    def forward(self, x, mask):
        noise = torch.randn(x.shape[0], NOISE_CHANNELS, *x.shape[-2:], device=x.device, dtype=x.dtype)
        return self.unet(torch.cat([x, noise], 1).contiguous(memory_format=torch.channels_last), mask)


def ocean_unet():
    """native.native_network's UNet with the noise inputs (the same widths: width_channel_count)"""
    from Emulator import UNet
    return UNet(input_channel_count=4 * len(nat.STATE) + len(nat.FLUXES) + NOISE_CHANNELS,
                output_channel_count=nat.NETWORK_OUTPUTS, width_multiplier=npl.WIDTH_MULTIPLIER,
                width_channel_count=16, vector_inputs=nat.NETWORK_VECTOR_INPUTS,
                vector_outputs=nat.NETWORK_VECTOR_OUTPUTS)


def ice_unet():
    """the ice pilot's UNet with the noise inputs"""
    from Emulator import UNet
    return UNet(input_channel_count=icep.N_IN + NOISE_CHANNELS, output_channel_count=icep.OUTPUTS,
                width_multiplier=icep.WIDTH, width_channel_count=16, vector_inputs=icep.VECTOR_INPUTS,
                vector_outputs=icep.VECTOR_OUTPUTS)


def load_noisy(module, state):
    """state -> module (a Noisy): its own state_dict as saved, or a deterministic UNet's (the pilot's): the noise
    channels' first-layer weights 0, so the network starts out exactly as the deterministic one (models.load_trunk)"""
    if any(k.startswith("unet.") for k in state):
        module.load_state_dict(state)
        return
    own = module.unet.state_dict()
    with torch.no_grad():
        for name, value in state.items():
            if value.shape == own[name].shape:
                own[name].copy_(value)
            else:
                own[name].zero_()
                own[name][:, : value.shape[1]].copy_(value)
    module.unet.load_state_dict(own)


def fair_crps(x, y, n_members):
    """x (B M, ...) members (consecutive per sample), y (B M, ...) the truth repeated -> (B, ...) the fair CRPS
    (Emulator.om2_loss_functions.field_loss 'crps'); with 1 member the squared error"""
    if n_members == 1:
        return (x - y).pow(2)
    m = n_members
    xm = x.reshape(-1, m, *x.shape[1:])
    t = y.reshape(-1, m, *y.shape[1:])[:, 0]
    return (xm - t[:, None]).abs().mean(1) - 0.5 * (xm[:, :, None] - xm[:, None]).abs().sum((1, 2)) / (m * (m - 1))


def ice_day_loss(ice, mean_state, mean_flux, sum_split, truth, area_w, n_members=1):
    """the ice pilot's loss on one day: (state, flux, split) errors in std units, area-weighted; the fair CRPS over
    n_members members (the mean square error with 1)"""
    e = lambda p, t, s: (fair_crps(p / s[None, :, None], t / s[None, :, None], n_members) * area_w).sum(-1).mean(0)
    es = e(mean_state, truth[:, :18], ice.state_std)
    ef = e(mean_flux, truth[:, 18:24], ice.flux_std)
    ep = e(sum_split, truth[:, 24:28], ice.split_std)
    return es.mean() + 0.5 * ef[icep.PRED_FLUX].mean() + 0.5 * ep.mean(), es, ef, ep


def window(joint, data, loader, days, n_days, grad_days, losses, mask, area, device, n_members=1):
    """native_pool.window_loss for the joint step: -> (gradient-day loss, every day's (ocean, ice) loss). With
    n_members > 1, days holds each sample n_members times in a row (days.repeat_interleave) and the losses are the
    fair CRPS of those members."""
    c = joint.step.coupler
    memory = data.true_start(days, c.to_grid)
    last2_ice, frazil, parts = data.ice_start(days, device)
    ice_prev, ice_cur = last2_ice[:, :18], last2_ice[:, 18:]
    area_w = (joint.ice.area / joint.ice.area.sum()).float()[None, None]
    grad_loss, every = 0.0, []
    loader.request(days)
    for day in range(n_days):
        day_inputs = loader.get()
        if day + 1 < n_days:
            loader.request(days + day + 1)
        with_grad = day in grad_days and torch.is_grad_enabled()
        if with_grad:
            memory = memory.detach()
            ice_prev, ice_cur, frazil, parts = (x.detach() for x in (ice_prev, ice_cur, frazil, parts))
        blocks = memory.ring.unflatten(1, (2, nat.MEMORY_BLOCK_DAYS)).mean(2)
        day_sum, st_sum, fl_sum, sp_sum = 0.0, 0.0, 0.0, 0.0
        with torch.set_grad_enabled(with_grad):
            for k in range(nat.STEPS_PER_DAY):
                inputs = npl.step_inputs(day_inputs, k)
                args = (memory.last2, blocks, ice_prev, ice_cur, parts, frazil, inputs)
                with torch.autocast("cuda", dtype=torch.float16):
                    if with_grad:
                        out = recompute_in_backward(joint, *args, use_reentrant=False)
                    else:
                        out = joint(*args)
                pred, ice_new, ice_flux, split, frazil = out
                pred = pred.float()
                day_sum = day_sum + c.physical(c.at_ocean(pred).double(), inputs["steps"])
                st_sum, fl_sum, sp_sum = st_sum + ice_new, fl_sum + ice_flux, sp_sum + split
                memory = memory.advance(pred, inputs["steps"], c)
                ice_prev, ice_cur, parts = ice_cur, ice_new, ice_flux
            mean, std = c.normalisation.state(inputs["steps"] - nat.STEPS_PER_DAY // 2)
            day_z = c.to_grid(((day_sum / nat.STEPS_PER_DAY - mean) / std).float())
            truth = c.to_grid(data.day_z(days + day))
            ocean_loss = sum(w * fn(pred_t=day_z, target_t=truth, mask=mask, area=area, n_members=n_members)
                             for w, fn in losses)
            truth_ice = day_inputs["ice_truth"].clone()
            truth_ice[:, 24:28] /= nat.STEPS_PER_DAY        # the split as a daily mean per step, as the ice pilot's loss
            ice_loss = ice_day_loss(joint.ice, st_sum / nat.STEPS_PER_DAY, fl_sum / nat.STEPS_PER_DAY,
                                    sp_sum / nat.STEPS_PER_DAY, truth_ice, area_w, n_members)[0]
        every.append(torch.stack([ocean_loss.detach(), ice_loss.detach()]))
        if with_grad:
            grad_loss = grad_loss + (ocean_loss + ICE_WEIGHT * ice_loss) / len(grad_days)
    return grad_loss, torch.stack(every)


@torch.no_grad()
def free_run(joint, data_valid, loader, device, days=365):
    """one joint free run from ACCESS-OM2's state on 1 January VALID_YEAR: daily hemispheric ice area and volume,
    emulator and CICE, and the ocean's global and Ross/Weddell-shelf column heat anomalies against ACCESS-OM2"""
    c = joint.step.coupler
    d0 = torch.tensor([nat.year_start_step(VALID_YEAR) // nat.STEPS_PER_DAY], device="cpu")
    memory = data_valid.true_start(d0, c.to_grid)
    l2, frazil, parts = data_valid.ice_start(d0, device)
    ice_prev, ice_cur = l2[:, :18], l2[:, 18:]
    lat = torch.as_tensor(np.broadcast_to(data_valid.grid.latitude[:, None], data_valid.grid.mask.shape).ravel()
                          [data_valid.grid.ocean_cells].copy(), device=device)
    lon = torch.as_tensor(np.broadcast_to(data_valid.grid.longitude[None, :], data_valid.grid.mask.shape).ravel()
                          [data_valid.grid.ocean_cells].copy(), device=device) % 360
    area = joint.ice.area.float()
    ross = (lat < -72) & (lon > 160) & (lon < 210)
    weddell = (lat < -70) & ((lon > 300) | (lon < 20))
    rows = []
    loader.request(d0)
    for day in range(days):
        di = loader.get()
        if day + 1 < days:
            loader.request(d0 + day + 1)
        blocks = memory.ring.unflatten(1, (2, nat.MEMORY_BLOCK_DAYS)).mean(2)
        acc = 0.0
        for k in range(nat.STEPS_PER_DAY):
            inputs = npl.step_inputs(di, k)
            with torch.autocast("cuda", dtype=torch.float16):
                pred, ice_new, parts, _, frazil = joint(memory.last2, blocks, ice_prev, ice_cur, parts, frazil, inputs)
            pred = pred.float()
            acc = acc + c.physical(c.at_ocean(pred).double(), inputs["steps"])
            memory = memory.advance(pred, inputs["steps"], c)
            ice_prev, ice_cur = ice_cur, ice_new
        oc = (acc / nat.STEPS_PER_DAY)[0]
        mean, std = c.normalisation.state(inputs["steps"][:1] - nat.STEPS_PER_DAY // 2)
        truth = (data_valid.day_z(d0 + day).double() * std + mean)[0]
        t_ice = di["ice_truth"][0]
        emu_a, cice_a = ice_cur[0, icep.A].sum(0), t_ice[icep.A].sum(0)
        emu_v, cice_v = ice_cur[0, icep.V].sum(0), t_ice[icep.V].sum(0)
        heat = lambda x, m: (x[0] * c.cell_area * m).sum() / (c.cell_area * m).sum()
        row = [day + 1] + [float((x * area * m).sum() / 1e12) for x in (emu_a, cice_a) for m in (lat > 0, lat < 0)] \
              + [float((x * area * m).sum() / 1e12) for x in (emu_v, cice_v) for m in (lat > 0, lat < 0)] \
              + [float((heat(oc, m) - heat(truth, m)) / 1e9) for m in (torch.ones_like(ross), ross, weddell)]
        rows.append(row)
        if not torch.isfinite(pred).all():
            print(f"FREE non-finite on day {day + 1}", flush=True)
            break
        if (day + 1) % 30 == 0 or day == days - 1:
            print(f"FREE day {day + 1}: ice area N {row[1]:.2f}/{row[3]:.2f} S {row[2]:.2f}/{row[4]:.2f} M km2, volume "
                  f"N {row[5]:.1f}/{row[7]:.1f} S {row[6]:.1f}/{row[8]:.1f} 10^3 km3 (emulator/CICE); column heat - "
                  f"ACCESS: global {row[9]:.3f}, Ross {row[10]:.2f}, Weddell {row[11]:.2f} GJ/m2", flush=True)
    return rows


def main():
    rank, world, device = npl.setup()
    RUN.mkdir(parents=True, exist_ok=True)
    grid, normalisation, coupler, _, losses, mask, area = npl.build(device)
    network = nat.native_network(npl.WIDTH_MULTIPLIER)
    network.tendency_network.compile()
    step = JointStep(network, coupler).to(device)
    lat = torch.from_numpy(np.broadcast_to(grid.latitude[:, None], grid.mask.shape).ravel()[grid.ocean_cells].copy()).float()
    stats = torch.load(ROOT / "ice" / "stats_1970.pt")
    ice = icep.IceStep(grid.mask, torch.from_numpy(grid.ocean_cells).long(), torch.from_numpy(grid.area).float(),
                       lat, stats).to(device)
    ice.unet = ice.unet.to(memory_format=torch.channels_last)
    joint = Joint(step, ice, grid, device).to(device)
    ckpt = RUN / "checkpoint.pt"
    epoch0, updates = 0, 0
    opt = torch.optim.Adam([{"params": step.network.parameters(), "lr": LR_OCEAN},
                            {"params": ice.unet.parameters(), "lr": LR_ICE}])
    scaler = torch.amp.GradScaler("cuda")
    if ckpt.exists():
        s = torch.load(ckpt, map_location=device, weights_only=False)
        step.network.load_state_dict(s["network"]); ice.unet.load_state_dict(s["ice"])
        opt.load_state_dict(s["optimizer"]); scaler.load_state_dict(s["scaler"])
        epoch0, updates = s["epoch"], s["updates"]
    else:
        o = torch.load(OCEAN_START, map_location=device, weights_only=False)
        step.network.load_state_dict(o.get("network", o))
        ice.unet.load_state_dict(torch.load(ICE_START, map_location=device, weights_only=False)["unet"])
    data = JointData(range(TRAIN_YEARS[0], TRAIN_YEARS[1] + 1), grid, normalisation, device)
    loader = JointLoader(data, npl.GridTables(grid, device), device)
    vdata = JointData([VALID_YEAR - 1, VALID_YEAR], grid, normalisation, device)
    vloader = JointLoader(vdata, npl.GridTables(grid, device), device)
    gen = torch.Generator().manual_seed(100 + rank + 1000 * epoch0)
    first_day = nat.year_start_step(TRAIN_YEARS[0]) // nat.STEPS_PER_DAY + nat.MEMORY_DAYS
    last_day = nat.year_start_step(TRAIN_YEARS[1] + 1) // nat.STEPS_PER_DAY
    v0 = nat.year_start_step(VALID_YEAR) // nat.STEPS_PER_DAY
    vstarts = v0 + 10 + torch.arange(16) * 20
    params = list(step.network.parameters()) + list(ice.unet.parameters())
    epochs = [(w, g) for w, g, n in SCHEDULE for _ in range(n)]
    log = RUN / "epochs.csv"
    if rank == 0 and not log.exists():
        log.write_text("epoch,updates,window,train_ocean,train_ice,valid_ocean,valid_ice,valid_ocean_d1,valid_ocean_d10,"
                       "valid_ocean_d40,valid_ice_d1,valid_ice_d10,valid_ice_d40,minutes\n")
    for epoch in range(epoch0, len(epochs)):
        n_days, n_grad = epochs[epoch]
        t0 = time.time()
        tr = []
        for _ in range(BATCHES_PER_EPOCH):
            days = torch.randint(first_day, last_day - n_days, (BATCH_PER_GPU,), generator=gen)
            grad_days = set(torch.randperm(n_days, generator=gen)[:n_grad].tolist())
            for g, base in zip(opt.param_groups, (LR_OCEAN, LR_ICE)):
                g["lr"] = base * min(1.0, (updates + 1) / WARMUP_UPDATES)
            tt = [time.time()]
            loss, every = window(joint, data, loader, days, n_days, grad_days, losses, mask, area, device)
            if SMOKE: torch.cuda.synchronize(); tt.append(time.time())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if SMOKE: torch.cuda.synchronize(); tt.append(time.time())
            for p in params:
                if p.grad is None and p.requires_grad:
                    p.grad = torch.zeros_like(p)
            if world > 1:
                npl.allreduce_gradients(params, world)
            if SMOKE: torch.cuda.synchronize(); tt.append(time.time())
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(params, CLIP_NORM)
            scaler.step(opt); scaler.update()
            updates += 1
            tr.append(every.mean(0))
            if SMOKE:
                torch.cuda.synchronize()
                tt.append(time.time())
                print(f"rank {rank} update {updates} {time.time() - t0:.1f} s: window {tt[1]-tt[0]:.1f} backward {tt[2]-tt[1]:.1f} "
                      f"allreduce {tt[3]-tt[2]:.1f} optimiser {tt[4]-tt[3]:.1f} grad days {sorted(grad_days)}", flush=True)
            if rank == 0 and (SMOKE or updates % 10 == 0):
                print(f"epoch {epoch} update {updates} window {n_days} loss {loss.item():.4f} ocean {every[:, 0].mean():.4f} "
                      f"ice {every[:, 1].mean():.4f} gn {gn.item():.2f} {time.time() - t0:.0f} s", flush=True)
        tr = torch.stack(tr).mean(0)
        # validation: 40-day windows from ACCESS-OM2's state in VALID_YEAR, one start per GPU
        with torch.no_grad():
            per = vstarts[rank::world][:1] if world <= 16 else vstarts[:1]
            _, vd = window(joint, vdata, vloader, per, 40 if not SMOKE else 5, set(), losses, mask, area, device)
        if world > 1:
            dist.all_reduce(vd); vd /= world; dist.all_reduce(tr); tr /= world
        if rank == 0:
            d = lambda i: vd[min(i, len(vd) - 1)]
            row = [epoch + 1, updates, n_days, tr[0], tr[1], vd[:, 0].mean(), vd[:, 1].mean(), d(0)[0], d(9)[0], d(39)[0],
                   d(0)[1], d(9)[1], d(39)[1], (time.time() - t0) / 60]
            with open(log, "a") as f:
                f.write(",".join(f"{float(x):.5g}" for x in row) + "\n")
            print(f"VALID epoch {epoch + 1}: ocean {row[5]:.4f} (d1 {row[7]:.4f} d10 {row[8]:.4f} d40 {row[9]:.4f}); "
                  f"ice {row[6]:.4f} (d1 {row[10]:.4f} d10 {row[11]:.4f} d40 {row[12]:.4f}); {row[13]:.1f} min", flush=True)
            torch.save({"network": step.network.state_dict(), "ice": ice.unet.state_dict(), "optimizer": opt.state_dict(),
                        "scaler": scaler.state_dict(), "epoch": epoch + 1, "updates": updates}, str(ckpt) + ".tmp")
            os.replace(str(ckpt) + ".tmp", ckpt)
    if rank == 0:
        rows = free_run(joint, vdata, vloader, device, FREE_DAYS)
        torch.save(rows, RUN / f"free_run_{VALID_YEAR}.pt")
    if world > 1:
        dist.barrier()


if __name__ == "__main__":
    main()
