"""The transport pilot: the strict pilot (epoch 59) carried on with two losses in place of the drift (bias) and growth
losses, which acted only at flagged cells / on a few bred patterns:
1. Transport bias, everywhere. Per cell, the network's transport (its converged face fluxes, after the limiter) summed
   over the window's first MONTH_DAYS days against ACCESS-OM2's over the same days (targets.py: the budget split, so
   downslope mixing is in it), in units of that 30-day sum's std over 1970-1980. A per-window error is mostly noise;
   the bias is its mean over many windows. So the loss is ebar . e: ebar the running (EMA, all GPUs) mean error per
   cell, held fixed; its gradient is that of |ebar|^2 / 2, the squared bias, estimated from many windows, not 4.
2. Local restoring. On each gradient day a twin of each start carries a smooth random anomaly in the heat and salt
   columns (last2 and the ring: persistent); per cell, the anomaly's growth over the day as a rate a year,
   lambda = 365 <(d1 - d0) d0> / <d0^2>, < > running means (EMA, all GPUs) over many twins: one twin's is mostly noise
   (the first smoke: penalty 25, gradient norm 1,000). The loss is relu(lambda) . 365 (d1 - d0) d0 / <d0^2>, lambda
   held fixed: the gradient of relu(lambda)^2 / 2, cell by cell (the growth loss summed one norm over the globe,
   which a few hot spots dominate).
Run directory native/transport_pilot (a copy of strict_pilot's checkpoint)."""
import os
import sys
from pathlib import Path
import torch
import torch.distributed as dist
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
from Experiment import native_pool as np_

np_.STAGES = np_.STAGES[:3]
np_.EPOCHS = 70
np_.RUN = Path("/scratch/pawsey0364/txs156/OM2-emulator/native/transport_pilot")
HERE = Path("/scratch/pawsey0364/txs156/OM2-emulator/research/transport_pilot")
MONTH_DAYS = 30
BIAS_ALPHA = 0.05                   # the running mean's weight of each update (~20 updates x 64 windows)
TRANSPORT_WEIGHT = 10.0               # smoke at 1.0: |ebar|^2 ~0.002 against an MSE of ~0.3, a negligible share
RESTORE_WEIGHT = 10.0
RESTORE_AMP, RESTORE_SMOOTH, RESTORE_BANK = 0.3, 4, 128
RESTORE_ALPHA = 0.005               # per gradient day (10 an update): ~20 updates
if os.environ.get("SMOKE"):
    np_.EPOCHS, np_.BATCHES_PER_EPOCH, np_.VALID_STARTS = 61, int(os.environ.get("SMOKE_BATCHES", 3)), 8
    np_.SNAPSHOT_EVERY, np_.DRIFT_DAYS = 100, 60
    np_.RUN = Path("/scratch/pawsey0364/txs156/OM2-emulator/native/transport_pilot_smoke")

_rec = {}
_converge = nat.FaceTransport.converge
def _converge_recorded(self, *args):
    out = _converge(self, *args)
    _rec["conv"] = out
    return out
nat.FaceTransport.converge = _converge_recorded


class State:
    targets = None      # (days, 2, N) ACCESS-OM2's daily transport, on the GPU
    first_day = None
    scale = None        # (2, N) std of its MONTH_DAYS-day sums over the training years
    ebar = None         # (2, N) the running mean error (scaled)
    bank = None         # (RESTORE_BANK, N) smooth unit fields
    num = den = None    # (2, N) running means of (d1 - d0) d0 and d0^2


def setup_state(c, device):
    t = []
    for y in range(np_.TRAIN_YEARS[0], np_.VALID_YEAR + 1):
        d = torch.load(HERE / f"targets_{y}.pt", weights_only=False)
        if State.first_day is None:
            State.first_day = d["day0"]
        t.append(d["transport"])
    t = torch.cat(t)                                                             # float32, host
    n_train = nat.year_start_step(np_.TRAIN_YEARS[1] + 1) // nat.STEPS_PER_DAY - State.first_day
    x = torch.nan_to_num(t[:n_train].double())
    cs = torch.cat([torch.zeros_like(x[:1]), x.cumsum(0)])
    sums = (cs[MONTH_DAYS:] - cs[:-MONTH_DAYS])[1:]                              # skip the first (nan) day
    s = sums.std(0)
    State.scale = torch.maximum(s, 0.1 * s.median(-1, keepdim=True).values).float().to(device)
    del x, cs, sums
    State.targets = t.to(device)
    w = (c.cell_area / c.cell_area.sum()).double().cpu()
    gm = (torch.nan_to_num(t[1:400].double()) * w).sum(-1)
    print(f"targets: global mean / rms (should be ~0): heat {float(gm[:, 0].abs().max() / t[1:400, 0].double().pow(2).mean().sqrt()):.2e}, "
          f"salt {float(gm[:, 1].abs().max() / t[1:400, 1].double().pow(2).mean().sqrt()):.2e}; scale median heat "
          f"{float(State.scale[0].median()) / 86400 / 30:.1f} W/m2, salt {float(State.scale[1].median()):.3g} kg/m2 per 30 days", flush=True)
    State.ebar = torch.zeros_like(State.scale)
    State.num = torch.zeros_like(State.scale)
    State.den = torch.full_like(State.scale, RESTORE_AMP ** 2)
    g = torch.Generator(device="cpu").manual_seed(12345)
    mask = c.mask.to(device=device, dtype=torch.float64)
    bank = []
    for _ in range(RESTORE_BANK):
        f = c.to_grid(torch.randn(1, 1, len(c.ocean_index), generator=g, dtype=torch.float64).to(device))[0, 0]
        for _ in range(RESTORE_SMOOTH):
            s_, n_ = f * mask, mask.clone()
            for sh, dim in ((1, -1), (-1, -1), (1, -2), (-1, -2)):
                s_ = s_ + torch.roll(f * mask, sh, dim); n_ = n_ + torch.roll(mask, sh, dim)
            f = s_ / n_.clamp(min=1) * mask
        z = c.at_ocean(f[None, None])[0, 0]
        bank.append((z / z.std()).float())
    State.bank = torch.stack(bank)


def window_loss(step, coupler, data, memory, days, loader, grad_days, losses, mask, area, input_noise=0.0,
                n_days=np_.WINDOW_DAYS, offset=None, drift_weight=None, growth_modes=None):
    """As native_pool.window_loss, with the transport-bias and restoring losses on the gradient days (training only).
    Returns (loss, every day's loss, memory[, transport bias |ebar|^2, mean restoring penalty])."""
    c = step.coupler
    if State.targets is None:
        setup_state(c, memory.last2.device)
    training = torch.is_grad_enabled() and len(grad_days) > 0
    scoring = training and n_days >= MONTH_DAYS and (offset is None or float(offset.abs().max()) < 1e-2)

    def one_step(last2, blocks, inputs_list):
        inputs = dict(zip(np_.STEP_KEYS, inputs_list))
        forcing, fluxes = c(last2[:, -6:], inputs)
        prior = torch.cat([c.to_grid(blocks[:, 0]), c.to_grid(blocks[:, 1]), last2], dim=1)
        out = step(prior, forcing, inputs["steps"], fluxes, inputs["aice"])
        return out, c.at_ocean(_rec["conv"]) / c.cell_area.double()

    grad_loss, every_day, restore_sum, restore_vals = 0.0, [], 0.0, []
    B = len(days)
    T_sum = torch.zeros(B, 2, len(c.ocean_index), dtype=torch.float64, device=memory.last2.device)
    loader.request(days)
    for day in range(n_days):
        day_inputs = loader.get()
        if day + 1 < n_days:
            loader.request(days + day + 1)
        with_grad = day in grad_days
        if with_grad:
            memory = memory.detach()
        twin = with_grad and training
        if twin:
            idx = torch.randint(len(State.bank), (B, 2), device=State.bank.device)
            sign = torch.randint(0, 2, (B, 2, 1), device=State.bank.device).float() * 2 - 1
            v = RESTORE_AMP * sign * State.bank[idx]                                       # (B, 2, N) z
            vg = c.to_grid(v)
            l2 = memory.last2 + 0
            l2_t = l2.clone(); l2_t[:, 0:2] += vg; l2_t[:, 6:8] += vg
            ring_t = memory.ring.clone(); ring_t[:, :, 0:2] += v[:, None].to(ring_t.dtype)
            memory = nat.NativeMemory(torch.cat([l2, l2_t]), torch.cat([memory.ring, ring_t]),
                                      torch.cat([memory.day_sum, memory.day_sum]), memory.phase)
        blocks = memory.ring.unflatten(1, (2, nat.MEMORY_BLOCK_DAYS)).mean(2)
        day_sum = 0.0
        with torch.set_grad_enabled(with_grad and torch.is_grad_enabled()):
            for k in range(nat.STEPS_PER_DAY):
                inputs = np_.step_inputs(day_inputs, k)
                args = [inputs[key] for key in np_.STEP_KEYS]
                if twin:
                    args = [torch.cat([a, a]) for a in args]
                with torch.autocast("cuda", dtype=torch.float16):
                    if with_grad:
                        pred, T = np_.recompute_in_backward(one_step, memory.last2, blocks, args, use_reentrant=False)
                    else:
                        pred, T = one_step(memory.last2, blocks, args)
                pred = pred.float()
                if scoring and day < MONTH_DAYS:
                    T_sum = T_sum + (T[:B].double() if with_grad else T[:B].double().detach())
                day_sum = day_sum + c.physical(c.at_ocean(pred[:B]).double(), inputs["steps"])
                memory = memory.advance(pred, torch.cat([inputs["steps"]] * 2) if twin else inputs["steps"], c)
            if twin:     # per cell, the anomaly's growth over the day, a rate a year; the twin is dropped
                d1 = c.at_ocean(memory.last2[B:, 6:8] - memory.last2[:B, 6:8]).float()
                g = ((d1 - v) * v).mean(0)                                                 # (2, N)
                stats = torch.stack([g.detach(), (v ** 2).mean(0)])
                if dist.is_initialized():
                    dist.all_reduce(stats)
                    stats /= dist.get_world_size()
                State.num = (1 - RESTORE_ALPHA) * State.num + RESTORE_ALPHA * stats[0]
                State.den = (1 - RESTORE_ALPHA) * State.den + RESTORE_ALPHA * stats[1]
                lam = 365.0 * State.num / State.den                                         # (2, N) a year
                w = (c.cell_area / c.cell_area.sum()).float()
                restore_sum = restore_sum + (torch.relu(lam) * 365.0 * g / State.den * w).sum()
                restore_vals.append((torch.relu(lam) ** 2 * w).sum())
                memory = nat.NativeMemory(memory.last2[:B], memory.ring[:B], memory.day_sum[:B], memory.phase)
            mean, std = c.normalisation.state(inputs["steps"] - nat.STEPS_PER_DAY // 2)
            day_z = c.to_grid(((day_sum / nat.STEPS_PER_DAY - mean) / std).float())
            truth = data.day_z(days + day)
            truth = c.to_grid(truth if offset is None else truth + offset)
            loss = sum(weight * fn(pred_t=day_z, target_t=truth, mask=mask, area=area, n_members=1) for weight, fn in losses)
        every_day.append(loss.detach())
        if with_grad:
            grad_loss = grad_loss + loss / len(grad_days)
    if not training:
        return grad_loss, torch.stack(every_day), memory
    bias_value = torch.tensor(float("nan"), device=T_sum.device)
    if scoring:
        rows = torch.as_tensor(days, device=T_sum.device)[:, None] - State.first_day + torch.arange(MONTH_DAYS, device=T_sum.device)
        target = State.targets[rows].double().sum(1)                                     # (B, 2, N)
        e = ((T_sum - target) / State.scale).float()                                     # (B, 2, N)
        e_batch = e.detach().mean(0)
        if dist.is_initialized():
            dist.all_reduce(e_batch)
            e_batch /= dist.get_world_size()
        State.ebar = (1 - BIAS_ALPHA) * State.ebar + BIAS_ALPHA * torch.nan_to_num(e_batch)
        w = (c.cell_area / c.cell_area.sum()).float()
        grad_loss = grad_loss + TRANSPORT_WEIGHT * (State.ebar[None] * torch.nan_to_num(e) * w).sum() / B
        bias_value = ((State.ebar ** 2) * w).sum()
        if dist.get_rank() == 0 if dist.is_initialized() else True:
            lam = 365.0 * State.num / State.den
            print(f"  bias |ebar|^2 {float(bias_value):.4f}; lambda > 0 at heat {float((lam[0] > 0).float().mean()):.1%}, "
                  f"salt {float((lam[1] > 0).float().mean()):.1%}; median lambda {float(lam[0].median()):+.2f}, {float(lam[1].median()):+.2f} /yr", flush=True)
    grad_loss = grad_loss + RESTORE_WEIGHT * restore_sum / len(grad_days)
    return grad_loss, torch.stack(every_day), memory, bias_value, torch.stack(restore_vals).mean()


np_.window_loss = window_loss
np_.BIAS_WEIGHT = 0.0
if __name__ == "__main__":
    np_.main()
