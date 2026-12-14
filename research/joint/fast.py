"""
The coupled step (train.Joint: coupler, ice step, ocean step, both networks) as one function of tensors, compiled whole
with torch.compile, so the ~1,250 kernels a step (all but ~40 of them small elementwise ones in the coupler, the
limiter, the ice's faces and thermodynamics: diag/sections.py, 2026-12-14) are fused into a few. The same arithmetic
as train.Joint, train.JointStep (NativeStep.forward plus the frazil) and pilot.IceStep.forward, with four changes that
let it compile as one graph without recompiling:
  * the normalisation's means and stds at the step's offsets are computed once in the step (Normalisation._state,
    _flux), not through its memo (Python state keyed by the steps tensor's identity, which torch.compile guards on);
  * the noise inputs of the CRPS ensemble are drawn outside the compiled function and passed in, so a recomputed
    segment (checkpoint) draws the same noise from the restored RNG state;
  * the limiter's trimmed-cell counter (NativeStep.trimmed, trimmed_steps) is returned and added outside;
  * the CICE stress operator (stress_grid.cice_ops, sparse (N, N)) as gathers: each cell's <= K source cells and
    weights for both of the step parity's operators, on one index set.
And the ice network runs under float16 autocast as the ocean network does (its convolutions were float32: 27% of a
step's time); its physics stays in float32/float64 as before.

    joint = FastJoint(train.Joint(...))      # the same call and returns as train.Joint
"""
import torch
import torch.nn as nn

import train as T
from train import nat, icep


def ell(matrices):
    """sparse (N, M) matrices -> (N, K) long column indices on the union of their patterns and (len, N, K) weights
    (0 where a row has fewer than K)"""
    import numpy as np
    mats = [m.coalesce().cpu() for m in matrices]
    N, M = mats[0].shape
    keys = np.unique(np.concatenate([m.indices()[0].numpy() * M + m.indices()[1].numpy() for m in mats]))
    rows, cols = keys // M, keys % M
    start = np.searchsorted(rows, np.arange(N))
    pos = np.arange(len(keys)) - start[rows]
    K = int(pos.max()) + 1
    idx = torch.zeros(N, K, dtype=torch.long)
    idx[rows, pos] = torch.from_numpy(cols)
    weight = torch.zeros(len(mats), N, K, dtype=torch.float64)
    for k, m in enumerate(mats):
        at = np.searchsorted(keys, m.indices()[0].numpy() * M + m.indices()[1].numpy())
        weight[k, rows[at], pos[at]] = m.values().double()
    return idx, weight


class FastJoint(nn.Module):
    def __init__(self, joint):
        super().__init__()
        self.inner = joint
        self.step, self.ice = joint.step, joint.ice
        idx, weight = ell(joint.stress_ops)            # (same_index, to_ugrid): odd, even global MOM steps
        device = joint.year_starts.device
        self.register_buffer("stress_idx", idx.to(device), persistent=False)
        self.register_buffer("stress_w", weight.float().to(device), persistent=False)
        self.core = torch.compile(self._core, fullgraph=True, dynamic=False)

    def forward(self, last2, blocks, ice_prev, ice_cur, parts_prev, frazil_prev, inputs, carry=None):
        """carry: the previous step's normalisation (self.carry after that step's call): its means and stds at its own
        step and the one before are this step's at s-1 and s-2, so a step computes only its own (Normalisation's
        float64 einsums: 3 -> 1 a step). None: all computed (the first step of a rollout)."""
        B, (H, W) = last2.shape[0], last2.shape[-2:]
        norm, steps = self.step.coupler.normalisation, inputs["steps"]
        if carry is None:
            carry = (*norm._state(steps - 1), *norm._state(steps - 2))
        # the CRPS ensemble's noise, as train.Noisy draws it (ocean network first, then the ice's, in float32)
        noise_ice = torch.randn(B, T.NOISE_CHANNELS, H, W, device=last2.device)
        noise_ocean = torch.randn(B, T.NOISE_CHANNELS, H, W, device=last2.device)
        keys = ("steps", "top_cell_mass", "atm9", "atm9_prev", "records_prev", "restoring_target", "rest")
        # contiguous, so the compiled graph's guards (strides) are the same every step and day: no recompiles
        tensors = [x.contiguous() for x in (last2, blocks, ice_prev, ice_cur, parts_prev, frazil_prev)]
        pred, ice_new, ice_flux, split, frazil, trimmed, mean_all, std_all = self.core(
            *tensors, noise_ocean, noise_ice, *carry, *(inputs[k].contiguous() for k in keys))
        self.carry = (mean_all, std_all, carry[0], carry[1])
        # the step's normalisation into Normalisation's memo (keyed by the steps tensor), so the caller's
        # coupler.physical(pred, steps) and NativeMemory.advance reuse it instead of recomputing the einsums
        norm._memo_steps, norm._memo = (steps, getattr(steps, "_version", None)), {("state", 0): (mean_all, std_all)}
        with torch.no_grad():
            self.step.trimmed += trimmed
            self.step.trimmed_steps += B
        return pred, ice_new, ice_flux, split, frazil

    # -----------------------------------------------------------------------------------------------------
    def _core(self, last2, blocks, ice_prev, ice_cur, parts_prev, frazil_prev, noise_ocean, noise_ice,
              mean_b, std_b, mean_2, std_2, steps, top_cell_mass, atm9, atm9_prev, records_prev, restoring_target, rest):
        step, ice, joint = self.step, self.ice, self.inner
        c = step.coupler
        norm = c.normalisation
        mean_all, std_all = norm._state(steps)
        flux_mean_all = norm._flux(steps)
        B = last2.shape[0]
        # ---- train.Joint.forward
        ocean = (c.at_ocean(last2[:, -6:]).double() * std_b + mean_b).float()                 # end of s-1
        sst, sss, u, v = ocean[:, 2], ocean[:, 3], ocean[:, 4], ocean[:, 5]
        m1 = top_cell_mass.float()
        melt = ((nat.FREEZING_SLOPE * sss - sst) * nat.CP0 * m1 / nat.STEP_SECONDS).clamp(min=T.MELT_CAP)
        frzmlt = torch.where(frazil_prev > 0, frazil_prev, torch.minimum(melt, torch.zeros_like(melt)))
        slope = ice.ocean_mean[5:7][None, :, None].expand(B, 2, sst.shape[-1])
        partner = torch.cat([torch.stack([sst, sss, u, v, frzmlt], 1), slope], 1)
        with torch.autocast("cuda", enabled=False):
            ice_new, ice_flux, split = self._ice(ice_prev.float(), ice_cur.float(), atm9.float(), partner.float(),
                                                 joint.step_in_year(steps), noise_ice)
        a = ice_cur[:, icep.A].sum(1).clamp(0, 1).float()
        surface = ocean[:, nat.SURFACE_FOR_COUPLER]
        ocean2 = (c.at_ocean(last2[:, :6]).double() * std_2 + mean_2).float()                  # end of s-2
        s2 = ocean2[:, nat.SURFACE_FOR_COUPLER]
        bulk = nat.native_open_ocean_fluxes(records_prev, 1.0 - a,
                                            torch.stack([s2[:, 0] + 273.15, s2[:, 1], s2[:, 2]], 1))
        restoring = nat.restoring_salt_flux(surface[:, 3], restoring_target.float(), m1, c.cell_area)
        prev = atm9_prev.float()
        rad = prev[:, 6] + prev[:, 5] * (1 - joint.alb)
        pre = (prev[:, 7] + prev[:, 8]) / 86400.0
        p = parts_prev.float()
        with torch.autocast("cuda", enabled=False):
            x = torch.stack([bulk[:, 2] - p[:, 4], bulk[:, 3] - p[:, 5]], 1).float()           # (B, 2, N)
            w = torch.where((steps % 2 == 0)[:, None, None], self.stress_w[1], self.stress_w[0])   # (B, N, K)
            tau = (x[:, :, self.stress_idx] * w[:, None]).sum(-1)
        add = torch.stack([bulk[:, 0] + (1 - a) * rad + p[:, 2] + p[:, 3] + frazil_prev,
                           bulk[:, 1] + (1 - a) * pre + p[:, 0],
                           tau[:, 0], tau[:, 1],
                           restoring + 1000.0 * p[:, 1]], 1)
        fluxes = rest.float() + add
        forcing = c.to_grid(((fluxes - flux_mean_all) / norm.flux_scale[None, :, None]).float())
        prior = torch.cat([c.to_grid(blocks[:, 0]), c.to_grid(blocks[:, 1]), last2], dim=1)
        pred, frazil, trimmed = self._ocean(prior, forcing, steps, fluxes, a, m1.double(), noise_ocean,
                                            mean_all, std_all, mean_b, std_b, flux_mean_all)
        return pred, ice_new, ice_flux, split, frazil.float(), trimmed, mean_all, std_all

    # -----------------------------------------------------------------------------------------------------
    def _ice(self, prev, cur, atm, ocean, k, noise):
        """pilot.IceStep.forward, its network under float16 autocast"""
        ice = self.ice
        A, V, S, EXT = icep.A, icep.V, icep.S, icep.EXT
        B, _, N = cur.shape
        z = lambda x, m, s: (x - m[None, :, None]) / s[None, :, None]
        doy = 2 * torch.pi * (k.float() % (365 * icep.SPD)) / (365 * icep.SPD)
        const = torch.stack([torch.sin(doy)[:, None].expand(B, N), torch.cos(doy)[:, None].expand(B, N),
                             ice.sinlat[None].expand(B, N)], 1)
        sm, am, om = (ice.state_mean * ice.state_mean_keep, ice.atm_mean * ice.atm_mean_keep,
                      ice.ocean_mean * ice.ocean_mean_keep)
        x = torch.cat([z(prev, sm, ice.state_std), z(cur, sm, ice.state_std),
                       z(atm, am, ice.atm_std), z(ocean, om, ice.ocean_std), const], 1)
        with torch.autocast("cuda", dtype=torch.float16):
            out = ice.unet.unet(torch.cat([ice.to_grid(x.float()), noise], 1).contiguous(memory_format=torch.channels_last),
                                ice.mask[None, None].expand(B, 1, -1, -1)).float()
        o = ice.at_ocean(out)
        ts = ice.tend_std[None, :, None]
        east, north = out[:, 0:15], out[:, 15:30]
        thermo = o[:, 30:45] * ts[:, EXT]
        ridge = o[:, 45:60] * ts[:, EXT]
        ridge = torch.cat([ridge[:, A], ridge[:, V] - ridge[:, V].mean(1, keepdim=True),
                           ridge[:, S] - ridge[:, S].mean(1, keepdim=True)], 1)
        ext = cur[:, EXT].double()
        thermo = torch.maximum(thermo.double(), -(ext + ridge.double()))
        y = (ext + thermo + ridge.double()).clamp_min(0)
        area = ice.area[None, None]
        scale = ice.to_grid((ice.tend_std[EXT].double()[None, :, None] * area).expand(B, 15, N))
        oe, on, of = ice.faces.transports(east, north, scale)
        big = torch.full_like(scale, 1e30)
        oe, on, of, _ = ice.faces.limit(oe, on, of, big, ice.to_grid(y * area))
        conv = ice.at_ocean(ice.faces.converge(oe, on, of)) / area
        ext_new = (y + conv).clamp_min(0)
        total = ext_new[:, A].sum(1, keepdim=True)
        ext_new = torch.cat([ext_new[:, A] / total.clamp_min(1.0), ext_new[:, 5:]], 1)
        rest = cur[:, 15:] + o[:, 60:63] * ts[:, 15:]
        new = torch.cat([ext_new.float(), rest], 1)
        thermo_v = thermo[:, V].sum(1)
        pred_flux = o[:, 63:] * ice.flux_std[icep.PRED_FLUX][None, :, None]
        fsalt = (icep.FSALT_PER_GROWTH * thermo_v / icep.DT).float()
        flux = torch.stack([pred_flux[:, 0], fsalt, pred_flux[:, 1], pred_flux[:, 2], pred_flux[:, 3], pred_flux[:, 4]], 1)
        dyn = ext_new.double() - ext - thermo
        split = torch.stack([thermo_v, dyn[:, V].sum(1), thermo[:, A].sum(1), dyn[:, A].sum(1)], 1).float()
        return new, flux, split

    # -----------------------------------------------------------------------------------------------------
    def _ocean(self, prior, forcing_z, steps, fluxes, aice, top_mass, noise, mean_all, std_all, mean_b, std_b,
               flux_mean_all):
        """train.JointStep.forward (NativeStep.forward with the frazil), the normalisation given"""
        step = self.step
        c = step.coupler
        n = step.n_prognostic
        latest = prior[:, -n:]
        x = torch.cat([prior, forcing_z], dim=1)
        mask = c.mask.to(dtype=x.dtype)[None, None]
        output = step.network.tendency_network.unet(torch.cat([x, noise.to(x.dtype)], 1).contiguous(
            memory_format=torch.channels_last), mask).float()
        scale = c.normalisation.tendency_std.to(latest.dtype)[None, :, None, None]
        stepped = latest + scale * output[:, :n]
        sst, sss = (c.at_ocean(stepped[:, [v]]).double()[:, 0] * std_all[:, v] + mean_all[:, v] for v in (2, 3))
        month = (torch.remainder(steps.double() / nat.STEPS_PER_DAY, 365.2425) / (365.2425 / 12)).long().clamp(0, 11)
        h = step.surface_depth[month]
        anomaly = fluxes.double() - flux_mean_all.double()
        heat, freshwater, salt = (anomaly[:, k] for k in (0, 1, 4))
        sst = sst + nat.STEP_SECONDS * heat / (nat.RHO0 * nat.CP0 * h)
        sss = sss + nat.STEP_SECONDS * (salt - sss * freshwater) / (nat.RHO0 * h)
        col_anomaly = c.at_ocean(latest[:, nat.COLUMNS]).double() * std_b[:, nat.COLUMNS].double()
        col_mean = col_anomaly / (nat.RHO0 * step.tie_depth) * torch.tensor([1 / nat.CP0, 1.0], dtype=torch.float64,
                                                                             device=col_anomaly.device)[None, :, None]
        k, rate = step.tie_k[month], step.tie_w[month] * (nat.STEP_SECONDS / (nat.SURFACE_TIE_DAYS * nat.DAY_SECONDS))
        sst = sst + rate[:, 0] * (k[:, 0] * col_mean[:, 0] - (sst - mean_all[:, 2].double()))
        sss = sss + rate[:, 1] * (k[:, 1] * col_mean[:, 1] - (sss - mean_all[:, 3].double()))
        lo, hi = step.surface_lo[month], step.surface_hi[month]
        sst, sss = torch.clamp(sst, lo[:, 0], hi[:, 0]), torch.clamp(sss, lo[:, 1], hi[:, 1])
        frazil = torch.relu(nat.FREEZING_SLOPE * sss - sst) * nat.CP0 * top_mass / nat.STEP_SECONDS
        sst = torch.maximum(sst, nat.FREEZING_SLOPE * sss)
        aice = aice.double()
        ceiling = nat.FREEZING_SLOPE * sss + nat.ICE_MARGIN[0] + nat.ICE_MARGIN[1] * (1 - aice)
        sst = torch.where(aice >= nat.ICE_LIMIT_FROM, torch.minimum(sst, ceiling), sst)
        sst_z = c.to_grid(((sst - mean_all[:, 2]) / std_all[:, 2])[:, None].to(stepped.dtype))
        sss_z = c.to_grid(((sss - mean_all[:, 3]) / std_all[:, 3])[:, None].to(stepped.dtype))
        mean, std = mean_all[:, nat.COLUMNS].double(), std_all[:, nat.COLUMNS].double()
        mean_before, std_before = mean_b[:, nat.COLUMNS].double(), std_b[:, nat.COLUMNS].double()
        col_fluxes = fluxes[:, nat.COLUMN_FLUXES]
        flux_mean = flux_mean_all[:, nat.COLUMN_FLUXES].double()
        prescribed = ((mean - mean_before - nat.STEP_SECONDS * flux_mean)
                      - nat.STEP_SECONDS * (col_fluxes.double() - flux_mean) * step.mouth)
        prescribed = prescribed - (prescribed * step.area_weight).sum(-1, keepdim=True)
        cell_scale = c.normalisation.tendency_std[nat.COLUMNS].double()[None, :, None] * std * c.cell_area.double()
        before = c.at_ocean(latest[:, nat.COLUMNS]).double() * std_before + mean_before
        rest = before + nat.STEP_SECONDS * col_fluxes.double() + prescribed
        capacity = nat.RHO0 * step.limit_depth * torch.tensor([nat.CP0, 1.0], dtype=torch.float64,
                                                              device=before.device)[:, None]
        surface = (c.at_ocean(latest[:, [2, 3]]).double() * std_b[:, [2, 3]].double() + mean_b[:, [2, 3]].double())
        column_mean = before / capacity
        lo, hi = step.faces.neighbour_range(c.to_grid(torch.minimum(column_mean, surface)).double(),
                                            c.to_grid(torch.maximum(column_mean, surface)).double())
        lo = torch.minimum(c.at_ocean(lo), torch.minimum(column_mean, surface))
        hi = torch.maximum(c.at_ocean(hi), torch.maximum(column_mean, surface))
        lo, hi = lo - nat.LIMIT_MARGIN * (hi - lo), hi + nat.LIMIT_MARGIN * (hi - lo)
        area = c.cell_area.double()
        room_up = c.to_grid(((hi * capacity - rest) * area).clamp(min=0)).double()
        room_down = c.to_grid(((rest - lo * capacity) * area).clamp(min=0)).double()
        out_east, out_north, out_fold, trimmed = step.faces.limit(
            *step.faces.transports(output[:, nat.COLUMNS], output[:, nat.FACES], c.to_grid(cell_scale)),
            room_up, room_down)
        network = c.at_ocean(step.faces.converge(out_east, out_north, out_fold)) / area
        column = rest + network
        columns_z = c.to_grid(((column - mean) / std).to(stepped.dtype))
        out = torch.cat([columns_z, sst_z, sss_z, stepped[:, 4:]], 1)
        return out, frazil, c.at_ocean(trimmed.double()).sum(0)


def window(joint, data, loader, days, n_days, grad_days, losses, mask, area, device, n_members=1, backward=None,
           recompute=True):
    """train.window, with each gradient day's backward run at the end of that day (backward(loss): e.g. the
    GradScaler's scale(loss).backward(); gradients add up in .grad) instead of one backward through every gradient day
    at the window's end: a gradient day starts from a detached state, so its graph is its own, and only one day's
    graph is held at a time. recompute=False keeps the day's whole graph instead of recomputing each step in
    backward. -> (the gradient days' mean loss, detached; every day's (ocean, ice) loss)."""
    c = joint.step.coupler
    memory = data.true_start(days, c.to_grid)
    last2_ice, frazil, parts = data.ice_start(days, device)
    ice_prev, ice_cur = last2_ice[:, :18], last2_ice[:, 18:]
    area_w = (joint.ice.area / joint.ice.area.sum()).float()[None, None]
    grad_loss, every, carry = 0.0, [], None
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
                inputs = T.npl.step_inputs(day_inputs, k)
                args = (memory.last2, blocks, ice_prev, ice_cur, parts, frazil, inputs, carry)
                with torch.autocast("cuda", dtype=torch.float16):
                    if with_grad and recompute:
                        out = T.recompute_in_backward(joint, *args, use_reentrant=False)
                    else:
                        out = joint(*args)
                pred, ice_new, ice_flux, split, frazil = out
                carry = joint.carry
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
            truth_ice[:, 24:28] /= nat.STEPS_PER_DAY
            ice_loss = T.ice_day_loss(joint.ice, st_sum / nat.STEPS_PER_DAY, fl_sum / nat.STEPS_PER_DAY,
                                      sp_sum / nat.STEPS_PER_DAY, truth_ice, area_w, n_members)[0]
        every.append(torch.stack([ocean_loss.detach(), ice_loss.detach()]))
        if with_grad:
            day_loss = (ocean_loss + T.ICE_WEIGHT * ice_loss) / len(grad_days)
            if backward is not None:
                backward(day_loss)
            grad_loss = grad_loss + day_loss.detach()
            # the day's graph is gone: what carries on is detached at the next gradient day anyway
            memory = memory.detach()
            ice_prev, ice_cur, frazil, parts = (x.detach() for x in (ice_prev, ice_cur, frazil, parts))
    return grad_loss, torch.stack(every)
