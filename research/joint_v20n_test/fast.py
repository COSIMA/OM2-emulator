"""
The coupled step of the pared-back joint emulator (v5, 2026-12-17): coupler, ice step and ocean step with both networks
(unet.ForwardUNet) as one function of tensors, compiled whole.

Kept: what MOM5 and CICE do. Heat and salt move between cells as transports across faces (the total is conserved); the
surface fluxes are the coupler's, CICE's and the replayed rest's; sea water does not go below its freezing point and the
heat that takes is the frazil that makes new ice; ice areas, volumes stay >= 0, the area <= 1, thicknesses in CICE's
categories; ice grows only where there is ice or frazil; CICE's drag; land and the corner mask.
Gone (v4 and before): the SST/SSS tie to the column, the climatological SST/SSS bounds, the velocity bound, the
transport limiter, the SST cap under ice, the bounds on the networks' inputs and on the drag, every damping,
smoothing, projection and augmentation, the bias and checkerboard losses, the 60-day memory.

    joint = FastJoint(train.Joint(...))
    pred, ice_new, ice_flux, split, frazil = joint(last2, eta2, ice_prev, ice_cur, parts, frazil, inputs, carry)
"""
from pathlib import Path

import surface
import math
import os
import torch
import torch.nn.functional as F
import torch.nn as nn
import torch.distributed as dist

import train as T
import unet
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


import baro
import friction
import balance

class FastJoint(nn.Module):
    def __init__(self, joint):
        super().__init__()
        self.inner = joint
        self.step, self.ice = joint.step, joint.ice
        idx, weight = ell(joint.stress_ops)            # (same_index, to_ugrid): odd, even global MOM steps
        device = joint.year_starts.device
        self.register_buffer("stress_idx", idx.to(device), persistent=False)
        self.register_buffer("stress_w", weight.float().to(device), persistent=False)
        stats = Path(__file__).parent / "vbound" / "velocity_stats_u.pt"          # its umask: MOM's wet corners
        # the corner (U-point) velocities: the wet corners and CICE's cell areas (vbound/cice_areas.pt)
        c = joint.step.coupler
        umask = torch.load(stats, weights_only=False)["umask"].to(device)
        self.register_buffer("umask", umask.double(), persistent=False)                     # (N,) at the cells
        self.register_buffer("umask_g", c.to_grid(umask.float()[None, None])[0, 0], persistent=False)   # (H, W)
        ar = torch.load(Path(__file__).parent / "vbound" / "cice_areas.pt", weights_only=False)
        self.register_buffer("tarea", ar["tarea"].float().to(device), persistent=False)
        self.register_buffer("uarea", ar["uarea"].float().to(device), persistent=False)
        ar = torch.load(Path(__file__).parent / "vbound" / "cice_areas.pt", weights_only=False)
        self.register_buffer("dxt", ar["dxt"].float().to(device), persistent=False)
        self.register_buffer("dyt", ar["dyt"].float().to(device), persistent=False)
        # the grid's angle (its i direction from true east) on the ocean cells: make_angle.py
        ang = torch.load(Path(__file__).parent / "vbound" / "grid_angle.pt", weights_only=False)["angle"].double()
        self.register_buffer("cos_angle", torch.cos(ang).float().to(device), persistent=False)
        self.register_buffer("sin_angle", torch.sin(ang).float().to(device), persistent=False)
        # MOM's depth on the ocean cells, for its z* top-cell thickness (melt potential, exact/meltpot_eta.py)
        import numpy as np, netCDF4
        tm = np.flatnonzero(np.load(Path(__file__).parent / "vbound" / "tmask.npy").ravel())
        with netCDF4.Dataset(T.ROOT / "rerun_step" / "output000" / "ocean" / "ocean_grid.nc") as g:
            ht = np.asarray(g["ht"][:].filled(0), dtype=np.float64).ravel()[tm]
            # v12: MOM's bottom drag, its own coefficient (roughness and tides, 0.001-0.007) and depth at the velocity points
            hu, cd = (np.ma.filled(g[k][:], 0).astype(np.float64).reshape(-1)[tm] for k in ("hu", "drag_coeff"))
            dx, dy = (torch.from_numpy(np.ma.filled(g[k][:], 0).astype(np.float64)) for k in ("dxt", "dyt"))
        # v13: MOM's Laplacian smoothing of sea level, per face: dt x (mean of the two cells' vel_micom_lap 2 dx dy / (dx + dy))
        # x face length / distance between the centres (m2 a step per m of difference; LAP_T, ocean_eta_smooth)
        ocean = c.mask.double().cpu().reshape(dx.shape); f = joint.step.faces
        k_ = ocean * SMOOTH_ETA * 2 * dx * dy / (dx + dy).clamp_min(1.0)
        roll = lambda a, d: 0.5 * (a + torch.roll(a, -1, d))
        top = lambda a: 0.5 * (a[-1] + a[-1].flip(-1))
        self.register_buffer("smooth_e", (nat.STEP_SECONDS * f.east.cpu() * roll(k_, -1) * roll(dy, -1) / roll(dx, -1).clamp_min(1.0)).to(device), persistent=False)
        self.register_buffer("smooth_n", (nat.STEP_SECONDS * f.north.cpu() * roll(k_, -2) * roll(dx, -2) / roll(dy, -2).clamp_min(1.0)).to(device), persistent=False)
        self.register_buffer("smooth_f", (nat.STEP_SECONDS * f.fold.cpu() * top(k_) * top(dx) / top(dy).clamp_min(1.0)).to(device), persistent=False)
        wet = umask.double().cpu().numpy() > 0
        assert ((hu > 0) & (cd > 0))[wet].all(), "a wet corner without MOM's depth or drag coefficient"
        self.register_buffer("drag_over_depth", torch.from_numpy(np.where(wet, cd / np.where(hu > 0, hu, 1.0), 0.0)).to(device), persistent=False)   # 1/m
        self.register_buffer("ht", torch.from_numpy(ht).to(device), persistent=False)
        # v20a (2026-12-24): the networks' scales fixed. ACCESS-OM2's per-cell, per-day climatology kept aside (self.clim,
        # self.clim_eta) for the loss's per-cell weighting only (v20 full: the step itself no longer reads it); the normalisation the
        # networks and the state's z-scores use becomes one mean and std per variable and depth class, constant in time
        # (fix_tables). A warmer ocean is then warm, not 5-10 of a cell's own std from its own normal
        global CLIM, ETA_FIXED
        norm_ = c.normalisation
        self.clim = nat.Normalisation({k: getattr(norm_, k).clone() for k in
                                       ("state_mean", "state_var", "state_std_floor", "flux_mean", "flux_scale", "tendency_std")}).to(device)
        self.clim_eta = EtaNorm(device)
        with torch.no_grad():
            area_ = c.cell_area.double().to(device)
            m_, v_ = fix_tables(norm_.state_mean, norm_.state_var, self.ht, area_, extensive=nat.COLUMNS)
            # the network's output unit (tendency_std x std) kept the same physical size on average: tendency_std (a typical
            # step's change in units of the cell's own std) x the area mean of old std / fixed std, per variable (the fixed
            # stds are 2-25 x the per-cell anomaly stds: SST ~12 C against ~0.55)
            old_sd = torch.maximum(norm_.state_var[0].clamp_min(0).sqrt(), norm_.state_std_floor)
            ratio = ((old_sd / v_.sqrt().clamp_min(1e-30)) * area_).sum(-1) / area_.sum()
            norm_.tendency_std.mul_(ratio)
            norm_.state_mean.zero_(); norm_.state_var.zero_()
            norm_.state_mean[0], norm_.state_var[0] = m_, v_
            norm_._memo_steps, norm_._memo = None, {}
            self.eta_norm = EtaNorm(device)
            m_, v_ = fix_tables(self.eta_norm.m[:, None], self.eta_norm.v[:, None], self.ht, area_, extensive=())
            old_e = torch.maximum(self.eta_norm.v[0].clamp_min(0).sqrt(), self.eta_norm.floor)
            self.eta_norm.tend = self.eta_norm.tend * float(((old_e / v_[0].sqrt().clamp_min(1e-30)) * area_).sum() / area_.sum())
            self.eta_norm.m.zero_(); self.eta_norm.v.zero_()
            self.eta_norm.m[0], self.eta_norm.v[0] = m_[0], v_[0]
        CLIM, ETA_FIXED = (self.clim, self.clim_eta), self.eta_norm
        # v20a (2026-12-24): the fixed geography the networks see in place of the per-cell climatology: where a cell is,
        # not what ACCESS-OM2's climate was there. log depth, Coriolis (2 Omega sin lat / 1e-4 s-1), log cell area (each
        # scaled to ~unit size). v20 full: no river-mouth channel (it was read from ACCESS-OM2's flux climatology); the
        # networks see the rivers in the forcing (the runoff in the freshwater flux)
        la = c.cell_area.double().log()
        geo = torch.stack([(self.ht.clamp_min(1.0).log() - math.log(1000.0)) / 1.5,
                           2 * 7.292e-5 * joint.ice.sinlat.double().to(device) / 1e-4,
                           (la - la.mean()) / la.std()], 0)
        self.register_buffer("geo", geo.float(), persistent=False)                                   # (3, N)
        # v20n test (2026-12-25): the mixed layer's tracked depth for entrainment on deepening (free runs, B = 1); < 0 unset
        self.register_buffer("h_track", -torch.ones(1, geo.shape[1], dtype=torch.float64, device=geo.device), persistent=False)
        self.register_buffer("geo_g", c.to_grid(geo.float()[None])[:, :, :, :] * c.mask, persistent=False)   # (1, 3, H, W)
        # v11: the most a current can carry in a step, half the cell's width (sqrt of its area) per step (the CFL limit)
        self.register_buffer("cfl_speed", (0.5 * joint.step.coupler.cell_area.double().sqrt() / nat.STEP_SECONDS).to(device), persistent=False)
        # v20 full (2026-12-24): no fitted surface-column relaxations (sst_mix2.pt, colmix.pt, surface_mixing_v7.pt: rates
        # and gaps fitted per cell and calendar month on ACCESS-OM2 1970-2003)
        self.baro, self.fast = baro.Barotropic(device), None      # fast: (b, U, V), set by the caller at a rollout's start (data.fast_start), then each step's
        # v20 full (2026-12-24): v16d's balance (a regression table fitted on ACCESS-OM2) is off since v16g_nobal (d_uv = 0);
        # not loaded
        self.balance, self.bal_tau = None, None
        self.hfric = friction.HorizontalFriction(device)                  # v16c: MOM5's horizontal friction on the currents
        self.core = torch.compile(self._core, fullgraph=True, dynamic=False)
        self.top = torch.compile(surface.budget, fullgraph=True, dynamic=False)      # v15e: on its own, see forward

    def forward(self, last2, eta2, ice_prev, ice_cur, parts_prev, frazil_prev, inputs, carry=None):
        """carry: the previous step's normalisation (self.carry after that step's call): its means and stds at its own
        step and the one before are this step's at s-1 and s-2, so a step computes only its own (Normalisation's
        float64 einsums: 3 -> 1 a step). None: all computed (the first step of a rollout)."""
        B, (H, W) = last2.shape[0], last2.shape[-2:]
        norm, steps = self.step.coupler.normalisation, inputs["steps"]
        first_ = carry is None      # the rollout's first step (carry is filled in just below)
        if carry is None:
            carry = (*norm._state(steps - 1), *norm._state(steps - 2))
        # the CRPS ensemble's noise, as train.Noisy draws it (ocean network first, then the ice's, in float32)
        noise_ice, noise_ocean = (self.noise(B, H, W, last2.device) for _ in range(2))
        shift_ice, shift_ocean = (net.grid.offsets(B, last2.device) for net in (self.ice.unet, self.step.network))
        keys = ("steps", "top_cell_mass", "atm9", "atm9_prev", "records_prev", "restoring_target", "rest")
        # contiguous, so the compiled graph's guards (strides) are the same every step and day: no recompiles
        tensors = [x.contiguous() for x in (last2, eta2, ice_prev, ice_cur, parts_prev, frazil_prev)]
        # v15e (2026-12-22): the ice's surface heat budget outside the whole step's graph (inside it the free run on the GPU
        # had the column heat wrong in every cell within its first days, on the CPU, uncompiled, right)
        cs = self.step.coupler; at = inputs["atm9"].double(); we, wn = at[:, 2], at[:, 3]
        wind = torch.stack([we * self.cos_angle + wn * self.sin_angle, wn * self.cos_angle - we * self.sin_angle], 1)
        sss = (cs.at_ocean(last2[:, -6:]).double() * carry[1] + carry[0])[:, 3]
        with torch.autocast("cuda", enabled=False):
            x = ice_cur.double()
            top = self.top(x[:, icep.A].contiguous(), x[:, icep.V].contiguous(), x[:, icep.S].contiguous(), x[:, 15].contiguous(),
                           torch.cat([at[:, :2], wind, at[:, 4:]], 1).contiguous(), x[:, 16:18].contiguous(), sss.contiguous(), icep.DT)
        pred, ice_new, ice_flux, split, frazil, mean_all, std_all, moved, tau_dep, tau_abs = self.core(
            *tensors, noise_ocean, noise_ice, shift_ocean, shift_ice, *carry, *(inputs[k].contiguous() for k in keys), self.step.coupler.at_ocean(self.fast[0][:, None])[:, 0].contiguous(), *(t.contiguous() for t in top))
        self.carry = (mean_all, std_all, carry[0], carry[1])
        with torch.autocast("cuda", enabled=False):
            pred = torch.cat([pred[:, :6], self.gravity(eta2, pred[:, 6:7], moved, tau_dep, steps).to(pred.dtype)], 1)
            # v16d: the surface current's balanced part (balance.py) follows sea level and the stress; the network's update
            # acts on the rest. u_new = u_net + B(eta_new, tau_new) - B(eta_old, tau_old)
            c_ = self.step.coupler; gr_ = lambda x: c_.to_grid(x[:, None])[:, 0]
            em_o, es_o = self.eta_norm.stats(steps - 1); em_n_, es_n_ = self.eta_norm.stats(steps)
            eta_old = c_.at_ocean(eta2[:, 1:2]).double()[:, 0] * es_o + em_o
            eta_new = c_.at_ocean(pred[:, 6:7].float()).double()[:, 0] * es_n_ + em_n_
            tau_old = tau_abs if (first_ or self.bal_tau is None) else self.bal_tau   # fix 2026-12-23: was `carry is None`, never true here, so a rollout's first step took the stress of whatever ran before
            month_ = (torch.remainder(steps.double() / nat.STEPS_PER_DAY, 365.2425) / (365.2425 / 12)).long().clamp(0, 11)
            # v16g_nobal (2026-12-23, ablation): the balance off; the speed cap below still acts once
            d_uv = 0.0
            uv_ = c_.at_ocean(pred[:, 4:6].float()).double() * std_all[:, 4:6].double() + mean_all[:, 4:6].double()
            uv_ = (uv_ + d_uv) * self.umask
            lim_ = self.cfl_speed.expand_as(uv_[:, 0]); sp_ = uv_.norm(dim=1)
            uv_ = uv_ * torch.where(sp_ > lim_, lim_ / sp_.clamp_min(1e-12), torch.ones_like(sp_))[:, None]
            uv_z = c_.to_grid(((uv_ - mean_all[:, 4:6].double()) / std_all[:, 4:6].double()).to(pred.dtype))
            pred = torch.cat([pred[:, :4], uv_z, pred[:, 6:]], 1)
        # the step's normalisation into Normalisation's memo (keyed by the steps tensor), so the caller's
        # coupler.physical(pred, steps) and NativeMemory.advance reuse it instead of recomputing the einsums
        norm._memo_steps, norm._memo = (steps, getattr(steps, "_version", None)), {("state", 0): (mean_all, std_all)}
        if NANCHK and NANCHK_LEFT[0] > 0:      # a diagnostic (NANCHK=1): the first non-finite outputs and inputs, named
            bad = {n: int((~torch.isfinite(x)).sum()) for n, x in
                   (("pred", pred), ("ice_new", ice_new), ("ice_flux", ice_flux), ("frazil", frazil),
                    *(("in_" + k, inputs[k]) for k in keys if torch.is_floating_point(inputs[k])),
                    *(("t%d" % i, x) for i, x in enumerate(tensors)))}
            bad = {n: v for n, v in bad.items() if v}
            if bad:
                NANCHK_LEFT[0] -= 1
                ch = {}
                for n, x in (("pred", pred), ("ice_new", ice_new), ("ice_flux", ice_flux)):
                    if n in bad:
                        ch[n] = (~torch.isfinite(x)).flatten(2).any(-1).any(0).nonzero().flatten().tolist()
                print(f"NANCHK rank {os.environ.get('RANK')}: steps {steps.tolist()} {bad} channels {ch}", flush=True)
        return pred, ice_new, ice_flux, split, frazil

    def gravity(self, eta2, eta_z, moved, tau_dep, steps):
        """v14: MOM's barotropic step on the fast part of sea level. The departure from the fitted mean is slow + fast; the
        water the network moves goes into the fast part where the sea is shallow (baro.share), so gravity spreads it; the
        slow part there is handed to gravity over HANDOVER days (the sum unchanged by it). -> eta (B, 1, H, W) z"""
        c, B = self.step.coupler, self.baro
        b, U, V = self.fast
        (em_b, es_b), (em_n, es_n) = self.eta_norm.stats(steps - 1), self.eta_norm.stats(steps)
        grid = lambda x: c.to_grid(x[:, None])[:, 0]
        # v20 full (2026-12-24): sea level itself, not its departure from ACCESS-OM2's fitted mean (v20a); baro is driven by
        # the full wind stress (_core), so the fast part holds the wind's set-up and the shelves' slow part is handed to it
        before = c.at_ocean(eta2[:, 1:2]).double()[:, 0] * es_b + em_b
        slow = grid(before) - b
        hand = B.share * slow * (nat.STEP_SECONDS / 86400.0 / baro.HANDOVER)
        give = B.share * grid(moved)
        b1, U, V = B(b + hand, U, V, grid(tau_dep[:, 0]), grid(tau_dep[:, 1]), give)
        self.fast = (b1, U, V)
        x = c.at_ocean(eta_z).double()[:, 0] * es_n + em_n + c.at_ocean((b1 - b - hand - give)[:, None])[:, 0]
        cap = torch.clamp(0.5 * self.ht, max=ETA_MAX)
        x = torch.minimum(torch.maximum(x, -cap), cap)
        return c.to_grid(((x - em_n) / es_n)[:, None].float()) * c.mask

    # -----------------------------------------------------------------------------------------------------
    @staticmethod
    def noise(B, H, W, device):
        return torch.randn(B, T.NOISE_CHANNELS, H, W, device=device)

    def _core(self, last2, eta2, ice_prev, ice_cur, parts_prev, frazil_prev, noise_ocean, noise_ice, shift_ocean, shift_ice,
              mean_b, std_b, mean_2, std_2, steps, top_cell_mass, atm9, atm9_prev, records_prev, restoring_target, rest, fast_eta,
              ts_new, snow_melt, ice_melt):
        step, ice, joint = self.step, self.ice, self.inner
        c = step.coupler
        norm = c.normalisation
        mean_all, std_all = norm._state(steps)
        flux_mean_all = None      # v20 full (2026-12-24): ACCESS-OM2's flux climatology is not read
        B = last2.shape[0]
        # ---- train.Joint.forward
        ocean = (c.at_ocean(last2[:, -6:]).double() * std_b + mean_b).float()                 # end of s-1
        sst, sss, u, v = ocean[:, 2], ocean[:, 3], ocean[:, 4], ocean[:, 5]
        # eta's slope at the end of s-1, as CICE gets it
        em, es = self.eta_norm.stats(steps - 1)
        eta = c.at_ocean(eta2[:, 1:2].float())[:, 0].double() * es + em                           # (B, N) m
        slope = self.eta_slope(eta)
        # the melt potential's top-cell mass at the end of s-1: MOM's z* (vertical_coordinate = 'zstar'), rho0 dzt0
        # (1 + eta / ht), dzt0 2.3035 m (exact/meltpot_eta.py: CICE's frzmlt to 4e-7 in January; the monthly mean
        # mass 7.8e-4). The restoring and the frazil keep the monthly mass the prepared residuals were made with
        m1_melt = (RHO0_MOM * DZT0_MOM * (1.0 + eta / self.ht[None])).float()
        # v20 full (2026-12-24): the restoring's top-cell mass from the state too (MOM's z*), not ACCESS-OM2's monthly
        # top_cell_mass table (there are no prepared residuals now)
        m1 = m1_melt
        # uncapped, as MOM sends it (CICE's frzmlt_1 = this to 1e-3, its -200 W/m2 meltlimit is CICE's own: exact/meltpot.py)
        melt = (nat.FREEZING_SLOPE * sss - sst) * nat.CP0 * m1_melt / nat.STEP_SECONDS
        frzmlt = torch.where(frazil_prev > 0, frazil_prev, torch.minimum(melt, torch.zeros_like(melt)))
        partner = torch.cat([torch.stack([sst, sss, u, v, frzmlt], 1), slope], 1)
        # JRA55-do's wind is true east / north; the ice's and ocean's vectors are along the grid, which turns by up to 180
        # deg in the Arctic: the wind along the grid (wind_axes.py: ice drift against it 0.07 -> 0.90 at the fold)
        atm = atm9.float()
        we, wn = atm[:, 2], atm[:, 3]
        atm = torch.cat([atm[:, :2], torch.stack([we * self.cos_angle + wn * self.sin_angle,
                                                  wn * self.cos_angle - we * self.sin_angle], 1), atm[:, 4:]], 1)
        a_ice = ice_cur[:, icep.A].sum(1).clamp(0, 1).double()
        warm = torch.relu(sst - nat.FREEZING_SLOPE * sss).double()
        on_ice = parts_prev[:, 4:6].double().pow(2).sum(1).add(1e-20).sqrt() / a_ice.clamp_min(1e-3)  # |strocnT| of s-1
        ustar = (on_ice / RHO_W).sqrt().clamp_min(USTAR_MIN)
        most = torch.minimum(frzmlt, torch.zeros_like(frzmlt)).double()             # the melt potential
        # v20f (2026-12-25): without CICE's -200 W/m2 meltlimit (a numerical limit of CICE's, not physics): the heat flux to
        # the ice's base is CICE's own -rho cp c_h u* (SST - T_f), up to all the top cell's excess heat. With the limit,
        # ice in water far above freezing could not melt: ice that reached the 12 m Persian Gulf cells (SST 23-28 C) sat
        # there with the bulk cooling off under it, and the water below went to 88 C (v20d + v20b ep3, ep7; Spartan)
        if MELT_LIMIT:
            most = most.clamp(min=T.MELT_CAP)
        bottom = torch.maximum(-RHO_W * CP_CICE * CHIO * ustar * warm, most)
        side = (1.6e-6 * (warm + 1e-12) ** 1.36 * icep.DT * torch.pi / (0.66 * 300.0)).clamp(0, 1)     # rside: Steele 1992
        side = -side * RHO_ICE * L_FRESH * ice_cur[:, icep.V].sum(1).double().clamp_min(0) / icep.DT / a_ice.clamp_min(1e-3)
        taken = a_ice * torch.maximum(bottom + side, most)
        if BASAL_MELT:
            # v19b (2026-12-24): the heat the ice takes from the water melts it. `taken` (W/m2 of cell, < 0) is given to the
            # ocean as a loss whatever the ice does; the ice's melt was the network's alone, so the energy could vanish and
            # multi-year ice thickened without end (v18d ep7 free run: ice volume N 37k -> 122k, S 2.7k -> 120k km3 in 10
            # years; Spartan diag/long_summary.py). Now that melt, -taken dt / (rho_i L), joins the budget's top melt as
            # the base the network may cancel at most CANCEL of, spread over the categories by area (CICE melts each
            # category's base by the same flux per area)
            a_cat = ice_cur[:, icep.A].double().clamp_min(0)
            share = a_cat / a_cat.sum(1, keepdim=True).clamp_min(1e-12)
            basal = (-taken).clamp_min(0) * icep.DT / (RHO_ICE * L_FRESH)              # m of ice per cell area
            ice_melt = ice_melt + (share * basal[:, None]).to(ice_melt.dtype)
        with torch.autocast("cuda", enabled=False):
            ice_new, ice_flux, split = self._ice(ice_prev.float(), ice_cur.float(), atm, partner.float(),
                                                 joint.step_in_year(steps), noise_ice, shift_ice, ts_new, snow_melt, ice_melt)
        # CICE's ice-ocean stress, computed (exact/closures.py, t2*.py: 1e-7 of CICE's own)
        ice_new = torch.cat([ice_new[:, :16], ice_new[:, 16:18] * self.umask.float(), ice_new[:, 18:]], 1)
        ice_new = self.ice_drag(ice_cur, ice_new, u, v)
        ice_flux = torch.cat([ice_flux[:, :4], self.ice_ocean_stress(ice_cur, ice_new, u, v)], 1)
        # the heat CICE's ice takes from the water (fhocn_ai, W/m2 of cell), computed (ice_therm_vertical.F90,
        # frzmlt_bottom_lateral; exact/fhocn_formula.py: 0.8% of CICE's where the water is 0.3 C above freezing, January
        # and July 1970). The network's own barely answered to the water's warmth: 1.5 C above freezing under thick
        # Antarctic ice it took 9 W/m2, and the water stayed near 0 C (v6, 2026-12-18)
        ice_flux = torch.cat([ice_flux[:, :2], taken[:, None].to(ice_flux.dtype), ice_flux[:, 3:]], 1)
        a = ice_cur[:, icep.A].sum(1).clamp(0, 1).float()
        surface = ocean[:, nat.SURFACE_FOR_COUPLER]
        ocean2 = (c.at_ocean(last2[:, :6]).double() * std_2 + mean_2).float()                  # end of s-2
        # the bulk formulae's currents on the tracer cells, as the tracer-cell data had them (native.u_to_t)
        ocean2 = torch.cat([ocean2[:, :4], self.u_to_t(ocean2[:, 4:6])], 1)
        s2 = ocean2[:, nat.SURFACE_FOR_COUPLER]
        # the open-water formulae take the wind as JRA55-do gives it, east / north, NOT along the grid: so does ACCESS-OM2 (with it
        # turned, MOM's stress is missed by 0.02 N/m2 in the Arctic, without by 0.002-0.006; prep_rest.py, 2026-12-17)
        bulk = nat.native_open_ocean_fluxes(records_prev, 1.0 - a,
                                            torch.stack([s2[:, 0] + 273.15, s2[:, 1], s2[:, 2]], 1))
        restoring = nat.restoring_salt_flux(surface[:, 3], restoring_target.float(), m1, c.cell_area)
        # v20 full (2026-12-24): MOM's SSS restoring is part of the OMIP forcing (default on); RESTORING=0 for scenarios
        restoring = restoring * RESTORING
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
        # v20 full (2026-12-24): no replay of ACCESS-OM2's residual ('rest': its fluxes less ours, on its own state). Only the
        # river runoff is kept from it, as forcing: rest's 6th channel (nonpme, ugrid/prep_heat_v4.py) is the JRA55-do v1.4
        # runoff (liquid + calving) as MOM received it; rest's freshwater channel equals it (corr 1.000, rms of the
        # difference 3e-6 against 2e-4 kg/m2/s, 1985: measure_rest.py). The rest dropped: heat rms 2.8 W/m2 away from the
        # 97 river cells (mean 0.0004), stress rms 1.6e-3 N/m2, salt 2.7e-5 kg/m2/s; the river cells' heat is the runoff's
        # own, computed now (cp0 SST runoff, below; ACCESS-OM2's fits cp0 x 17.8 C x runoff there)
        runoff = rest[:, 5].float()
        fluxes = add + torch.stack([torch.zeros_like(runoff), runoff, torch.zeros_like(runoff), torch.zeros_like(runoff),
                                    torch.zeros_like(runoff)], 1)
        # (a) the snowfall melting in open water, MOM's fprec_melt_heat (CICE's merge leaves it out; step s-1's
        # record as the rest of CICE's open-water terms): -Lf (1 - a) prsn, exact/heat_merge.py 3% -> 0.2% of the
        # heat poleward of 55 deg; (b) the heat of the freshwater flux, MOM's sfc_hflux_pme = cp0 pme_net SST
        # (0 C reference), pme_net = the step's freshwater flux - nonpme (river): at the end of step s-1. v20 full: and the
        # rivers' heat, MOM's sfc_hflux_from_runoff, at the same SST (runoff enters at the surface water's temperature): so
        # all the step's water brings cp0 SST F, and the SST equation's dilution -cp0 SST F takes it back out
        snow_melt = -LF_SNOW * (1 - a) * prev[:, 8] / 86400.0
        pme_heat = CP0_MOM * sst * fluxes[:, 1]
        fluxes = torch.cat([fluxes[:, :1] + (snow_melt + pme_heat)[:, None], fluxes[:, 1:]], 1)
        # v20 full (2026-12-24): the networks see the full fluxes over fixed global scales per channel (no climatology off)
        forcing = c.to_grid((fluxes / norm.flux_scale[None, :, None]).float())
        # v19f (2026-12-24): the water the ice took or gave in step s-1 (kg/m2/s, > 0 melt): the ice's fresh water less
        # the precipitation that fell on it (CICE's fresh_ai = rain/snow on the ice + melt - growth)
        a_prev = ice_prev[:, icep.A].sum(1).clamp(0, 1).float()
        f_ice = (p[:, 0] - pre * a_prev).double()
        pred, frazil, moved = self._ocean(last2, eta2, forcing, steps, fluxes, m1.double(), noise_ocean, shift_ocean,
                                   mean_all, std_all, mean_b, std_b, flux_mean_all, frazil_prev, a, fast_eta, ice_new[:, 16:18].double(), self.ice_at_corner(ice_new), f_ice, runoff.double())
        return (pred, ice_new, ice_flux, split, frazil.float(), mean_all, std_all, moved,
                fluxes[:, 2:4].double(), fluxes[:, 2:4].double())     # v20 full: gravity's wind is the full stress

    # -----------------------------------------------------------------------------------------------------
    def local_range(self, x):
        """(B, C, N) -> the lowest and highest over each cell and its ocean neighbours (east, west, north, south, across
        the fold), (B, C, N) each"""
        c = self.step.coupler
        g = c.to_grid(x)
        lo, hi = self.step.faces.neighbour_range(g, g)
        lo, hi = c.at_ocean(lo).to(x.dtype), c.at_ocean(hi).to(x.dtype)
        return torch.minimum(lo, x), torch.maximum(hi, x)

    def eta_slope(self, eta):
        """eta (B, N) m -> its slope (B, 2, N), as research/ice/ingest.py: centred differences over CICE's dxt, dyt,
        periodic in longitude, 0 where a neighbour is land or at the grid's first and last rows"""
        c = self.step.coupler
        g = c.to_grid(eta[:, None].float())[:, 0]
        m = c.to_grid(torch.ones_like(eta[:1, None]).float())[:, 0]
        e, w = torch.roll(g, -1, -1), torch.roll(g, 1, -1)
        me, mw = torch.roll(m, -1, -1), torch.roll(m, 1, -1)
        sx = (e - w) / (2 * self.dxt) * me * mw
        inner = (g[:, 2:] - g[:, :-2]) / (2 * self.dyt[1:-1]) * m[:, 2:] * m[:, :-2]
        sy = torch.cat([torch.zeros_like(g[:, :1]), inner, torch.zeros_like(g[:, :1])], 1)
        return c.at_ocean(torch.stack([sx, sy], 1))

    def u_to_t(self, uv):
        """corner velocities (B, 2, N) -> the tracer cells' mean of their wet corners (native.u_to_t): corners
        (j, i), (j, i-1), (j-1, i), (j-1, i-1), periodic in longitude"""
        c = self.step.coupler
        g, m = c.to_grid(uv.float()), self.umask_g
        west = lambda a: torch.roll(a, 1, -1)
        south = lambda a: torch.cat([torch.zeros_like(a[..., :1, :]), a[..., :-1, :]], -2)
        tot = g + west(g) + south(g) + south(west(g))
        n = m + west(m) + south(m) + south(west(m))
        return c.at_ocean(tot / n.clamp(min=1))

    def ice_at_corner(self, ice):
        """the ice's area fraction at the corners (B, N), as ice_ocean_stress's to_ugrid; 0 where CICE's dynamics are off (< 0.001)"""
        c = self.step.coupler
        x = c.to_grid(ice[:, icep.A].sum(1).clamp(0, 1)[:, None].float()) * self.tarea
        n = torch.cat([x[..., 1:, :], x[..., -1:, :]], -2)
        a = c.at_ocean(0.25 * (x + torch.roll(x, -1, -1) + n + torch.roll(n, -1, -1)) / self.uarea)[:, 0].double()
        return torch.where(a > 1e-3, a, torch.zeros_like(a))

    def ice_drag(self, ice_cur, ice_new, uocn, vocn):
        """v17 (2026-12-24): the ice-ocean drag acting on the ice, and the CFL limit on the ice's speed.
        The ocean already felt CICE's drag toward the ice (v14), the ice never felt it back: the network's ice velocity had
        nothing to slow it, and the balance-off free run's ice by the Siberian tripole reached 9-17 m/s, 8-27 m thick by
        day 330, dragging the Kara Sea shelf's water to the speed cap (Spartan diag/drift_uv.py). CICE's momentum
        equation, its water drag term only (ice_dyn: m du/dt = aiu rhow dragio |uo - ui| (uo - ui), m = rhoi x ice volume
        per area at the corner), implicit in time, so stable at any speed. Then the ice may not move more than half a cell
        a step, as the ocean's currents (the CFL limit)"""
        c = self.step.coupler
        ta, ua = self.tarea, self.uarea
        east = lambda a: torch.roll(a, -1, -1)
        north = lambda a: torch.cat([a[..., 1:, :], a[..., -1:, :]], -2)
        def to_u(a):
            x = c.to_grid(a[:, None].double())[:, 0] * ta
            return c.at_ocean((0.25 * (x + east(x) + north(x) + north(east(x))) / ua)[:, None])[:, 0]
        aiu = to_u(ice_cur[:, icep.A].sum(1).clamp(0, 1))
        mass = RHO_ICE * to_u(ice_cur[:, icep.V].sum(1).clamp_min(0))                              # kg/m2 at the corners
        ui = ice_new[:, 16:18].double()
        uo = torch.stack([uocn, vocn], 1).double()
        du = uo - ui
        k = icep.DT * RHO_W * DRAGIO * torch.where(aiu > 1e-3, aiu, torch.zeros_like(aiu)) * du.pow(2).sum(1).add(1e-12).sqrt()
        has = (mass + k) > 1e-6
        ui = torch.where(has[:, None], (mass[:, None] * ui + k[:, None] * uo) / torch.where(has, mass + k, torch.ones_like(k))[:, None], ui)
        lim = self.cfl_speed.expand_as(ui[:, 0]); sp = ui.norm(dim=1)
        ui = ui * torch.where(sp > lim, lim / sp.clamp_min(1e-12), torch.ones_like(sp))[:, None] * self.umask
        return torch.cat([ice_new[:, :16], ui.to(ice_new.dtype), ice_new[:, 18:]], 1)

    def ice_ocean_stress(self, ice_cur, ice_new, uocn, vocn):
        """CICE's drag (ice_dyn: strocn = rhow dragio aiu |du| du, du = ocean - ice at the corners, aiu = to_ugrid of
        the step's starting aice), then the term CICE's coupler subtracts: aice strocnT, strocnT = to_tgrid(strocn /
        aiu) with the step's final aice (research/ice/strocnT.py). Exact to 1e-7 against CICE's per-step output
        (January 1970; the top row's north neighbours are the row itself, as CICE's halo gives there) -> (B, 2, N)"""
        c = self.step.coupler
        ta, ua = self.tarea, self.uarea
        east = lambda a: torch.roll(a, -1, -1)
        west = lambda a: torch.roll(a, 1, -1)
        north = lambda a: torch.cat([a[..., 1:, :], a[..., -1:, :]], -2)
        south = lambda a: torch.cat([a[..., :1, :], a[..., :-1, :]], -2)
        def to_u(a):
            x = c.to_grid(a[:, None].float())[:, 0] * ta
            return 0.25 * (x + east(x) + north(x) + north(east(x))) / ua
        a0, a1 = ice_cur[:, icep.A].sum(1).clamp(0, 1), ice_new[:, icep.A].sum(1).clamp(0, 1)
        aiu0, aiu1 = to_u(a0), to_u(a1)
        du = c.to_grid(torch.stack([uocn, vocn], 1).float() - ice_new[:, 16:18].float())            # (B, 2, H, W)
        speed = du.pow(2).sum(1, keepdim=True).add(1e-20).sqrt()
        # CICE's dynamics act on its ice-extent u-cells only (iceumask: aiu > a_min = 0.001); strocn is 0 elsewhere
        strocn = RHO_W * DRAGIO * torch.where(aiu0 > 1e-3, aiu0, torch.zeros_like(aiu0))[:, None] * speed * du * self.umask_g
        # a safe denominator: a tiny aiu1 (1e-38) made strocn / aiu1 inf, x a1 = 0 -> NaN (joint_u2, 2026-12-16)
        has = aiu1[:, None] > 1e-3
        # aiu1 detached: d/d aiu1 of strocn / aiu1 is -strocn / aiu1^2, ~1e3-1e6 at the ice edge, which overflowed the
        # float16 backward of the networks (every gradient NaN at scales 8-256, joint_u2c/d 2026-12-16)
        per = torch.where(has, strocn / torch.where(has, aiu1[:, None], torch.ones_like(aiu1[:, None])).detach(),
                          torch.zeros_like(strocn)) * ua
        t = 0.25 * (per + west(per) + south(per) + south(west(per))) / ta
        return a1[:, None] * c.at_ocean(t)

    def _ice(self, prev, cur, atm, ocean, k, noise, shift, ts_new, snow_melt, ice_melt):
        """pilot.IceStep.forward, its network under float16 autocast"""
        ice = self.ice
        A, V, S, EXT = icep.A, icep.V, icep.S, icep.EXT
        B, _, N = cur.shape
        z = lambda x, m, s: (x - m[None, :, None]) / s[None, :, None]
        # v20a (2026-12-24): no day of year (the season comes with the atmosphere, as in CICE); the fixed geography instead
        const = torch.cat([self.geo[None].expand(B, -1, -1).float(), ice.sinlat[None, None].expand(B, 1, N).float()], 1)
        sm, am, om = (ice.state_mean * ice.state_mean_keep, ice.atm_mean * ice.atm_mean_keep,
                      ice.ocean_mean * ice.ocean_mean_keep)
        x = torch.cat([z(prev, sm, ice.state_std), z(cur, sm, ice.state_std),
                       z(atm, am, ice.atm_std), z(ocean, om, ice.ocean_std), const], 1)
        with torch.autocast("cuda", dtype=torch.float16):
            out = ice.unet(torch.cat([ice.to_grid(x.float()), noise], 1), ice.mask, shift).float()
        # v11d (2026-12-20): as the ocean network's (OUT_MAX): the step goes on from finite numbers whatever the network
        # gives. v11c's large run went non-finite first in the ice network's outputs (all 18 state channels, a validation
        # window's day 39, epoch 7; float16, the Arctic SST it was given already far out), then the ocean a step later
        out = torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).clamp(-OUT_MAX, OUT_MAX)
        o = ice.at_ocean(out)
        ts = ice.tend_std[None, :, None]
        east, north = out[:, 0:15], out[:, 15:30]
        thermo = o[:, 30:45] * ts[:, EXT]
        ridge = o[:, 45:60] * ts[:, EXT]
        ridge = torch.cat([ridge[:, A], ridge[:, V] - ridge[:, V].mean(1, keepdim=True),
                           ridge[:, S] - ridge[:, S].mean(1, keepdim=True)], 1)
        ext = cur[:, EXT].double()
        # CICE's new ice in open water (ice_therm_itd.F90 add_new_ice): the ocean's frazil heat freezes vnew = frzmlt dt /
        # (rho_i L) of ice, spread over the open water at no less than hfrazilmin: area vnew / max(vnew / a0, hfrazilmin),
        # in category 1, on top of the network's change of the existing ice (exact/newice.py: volume 4e-8, area 7.5e-5)
        vnew = ocean[:, 4].double().clamp_min(0) * icep.DT / (RHO_ICE * L_FRESH)
        open_water = (1 - ext[:, A].sum(1)).clamp_min(0)
        anew = torch.where(open_water > 1e-6, vnew / torch.maximum(vnew / open_water.clamp_min(1e-6),
                                                                  torch.full_like(vnew, HFRAZILMIN)), torch.zeros_like(vnew))
        thermo = thermo.double()
        # ice and snow grow only on ice that is there (new ice: the frazil's, below): without it the network's small
        # positive changes over open water piled up as volume without area, 96% of joint_u3's ice (exact/ice_runaway.py)
        there = ext[:, A].sum(1, keepdim=True) > AREA_GROWS
        thermo = torch.where(there, thermo, thermo.clamp(max=0))
        ridge = torch.where(there, ridge, torch.zeros_like(ridge))
        thermo = torch.cat([thermo[:, :1] + anew[:, None], thermo[:, 1:5], thermo[:, 5:6] + vnew[:, None],
                            thermo[:, 6:]], 1)
        # v15b (2026-12-22): the heat budget of the ice's surface (surface.py, CICE's) is the base of the melt at the top and
        # gives the surface temperature: the network's own stayed at -20 C through the summer once a free run had drifted,
        # and the Arctic never melted. The network gives the correction, either way (with it the melt from below and the
        # growth), but cancels at most CANCEL of the budget's melt. (v15 took the larger of the two: 30% too much melt
        # on CICE's own ice.) NET_TOTAL: weights trained before v15 give the whole change, their correction is the
        # difference from the budget
        # ice of category 1 thinned by dh loses the area of what was thinner than dh (thicknesses even from 0 to twice the mean)
        lost = torch.minimum(ext[:, 0] * ice_melt[:, 0] / (2 * ext[:, 5]).clamp_min(1e-9), ext[:, 0])
        base = torch.cat([lost[:, None], torch.zeros_like(ext[:, 1:5]), ice_melt, snow_melt], 1)
        none = torch.zeros_like(thermo[:, :4]); new_ice = torch.cat([anew[:, None], none, vnew[:, None], none, torch.zeros_like(snow_melt)], 1)
        change = thermo - new_ice if NET_TOTAL else thermo - new_ice - base
        thermo = new_ice + torch.where(base > 0, torch.minimum(change, -(1 - CANCEL) * base), change)
        if ICE_GROW_BOUND:
            # v18 (2026-12-24): growth at the base of existing ice is bounded by the heat conducted up through it (CICE's
            # thermodynamics: rho_i L dh/dt = k (T_bottom - T_surface) - F_ocean; here F_ocean = 0, so an upper bound),
            # k = 1 / (h_i / k_ice + h_s / k_snow) and the surface temperature of each category from the surface budget.
            # The network's growth had no bound: on the Siberian shelves and in the Weddell it grew 60-150 m of ice a year,
            # 1,000-2,400 x what conduction allows, until the ice took all the salt of 12-34 m columns (Spartan
            # diag/ice_budget.py, v17 e3 free run). Frazil (new_ice) is the ocean's own heat and stays as it is
            a_n = ext[:, A].clamp_min(1e-6); h_i = (ext[:, V] / a_n).clamp_min(0.05); h_s = (ext[:, S] / a_n).clamp_min(0.0)
            k_c = 1.0 / (h_i / surface.KICE + h_s / surface.KSNO)
            t_b = nat.FREEZING_SLOPE * ocean[:, 1:2].double()
            grow_max = ext[:, A] * k_c * torch.relu(t_b - ts_new.double()) * icep.DT / (RHO_ICE * L_FRESH)
            if LEAD_GROWTH:
                # v19i (2026-12-24): and ice growing in the cell's open water (leads, polynyas): CICE freezes the open
                # fraction's heat loss as new ice. Bound: conduction through new ice of CICE's hfrazilmin (5 cm) over the
                # open fraction, to the air temperature. With conduction through the existing ice alone the bound cut
                # 18-28% of the network's Antarctic freeze-up all winter (asked 97 -> kept 79 km3/day in June, ACCESS's
                # net 103; winter volume -25%; Spartan, v19h + v18f ep9, years 10-12)
                t_air = torch.minimum(atm[:, 0:1].double(), t_b)
                lead = (1 - ext[:, A].sum(1, keepdim=True).clamp(0, 1)) * surface.KICE / HFRAZILMIN * (t_b - t_air) * icep.DT / (RHO_ICE * L_FRESH)
                grow_max = torch.cat([grow_max[:, :1] + lead, grow_max[:, 1:]], 1)
            # v19 (2026-12-24): and snow-ice, CICE's flooding: snow heavy enough to push the ice below the waterline turns
            # the flooded snow to ice (hstar = h_s - (rho_w - rho_i) h_i / rho_s; dh_i = hstar rho_s / rho_w). With it, the
            # bound is CICE's own growth terms, no headroom fitted to ACCESS (ICE_GROW_HEADROOM default 1)
            hstar = torch.relu(h_s - (RHO_W - RHO_ICE) * h_i / RHO_SNOW)
            conduct = grow_max
            grow_max = grow_max + ext[:, A] * hstar * RHO_SNOW / RHO_W
            # v19c (2026-12-24): ice cannot be thicker than the water under it. As the ice's draft (h rho_i / rho_w, the
            # cell's mean over its ice) nears the column's depth, basal growth stops: no water to freeze, no brine into a
            # column that isn't there. v19 on v18d ep7 weights stopped at year 6.3 on a 12 m Ronne-front cell under 29 m
            # of ice, column salinity 50.7 (Spartan diag/sss_where.py). Geometry only
            h_cell = ext[:, V].sum(1, keepdim=True) / ext[:, A].sum(1, keepdim=True).clamp_min(1e-6)
            room = (1.0 - h_cell * RHO_ICE / RHO_W / self.ht.double()[None, None].clamp_min(1.0)).clamp(0.0, 1.0)
            grow_max = grow_max * room
            # v18b (2026-12-24): on the cell's total, with headroom. ACCESS's own ice grows at about the conduction rate
            # (limit / growth median 1.03-1.28) and beats it in 23-69% of growing cells (snow-ice, CICE's layer heat
            # storage; Spartan diag/bound_truth.py), and the network books the thickness remap's growth in the thicker
            # categories, whose own k is small: v18's per-category bound cut real growth, ice validation 0.90 against
            # 0.41 at epoch 3. So: the cell's positive growth beyond frazil may reach ICE_GROW_HEADROOM x the summed
            # conduction bound (x3 clips ~1-2% of ACCESS's growth; the runaway was 1,000-2,400 x), each category's
            # positive part scaled by the same factor
            grow = torch.relu(thermo[:, V] - new_ice[:, V])
            if WARM_NO_GROWTH:
                # v20h (2026-12-25): ice grows only on water at its freezing point (CICE: basal growth = conduction - the
                # ocean's heat, which at 1 K above freezing already beats conduction through thin ice). Where the water is
                # 0.5 K or more above freezing, no growth beyond frazil and no new area beyond frazil's: ice appeared in
                # the Gulf of Gabes at SST 16-26 C and covered it (v20g + v20b ep7; Spartan)
                cold_w = (ocean[:, 0:1].double() < t_b + 0.5).double()
                grow_max = grow_max * cold_w
                ta = thermo[:, A]
                thermo = torch.cat([new_ice[:, A] + torch.minimum(ta - new_ice[:, A], (ta - new_ice[:, A]) * cold_w), thermo[:, V], thermo[:, S]], 1)
            allowed = ICE_GROW_HEADROOM * grow_max.sum(1, keepdim=True)
            factor = torch.where(grow.sum(1, keepdim=True) > allowed, allowed / grow.sum(1, keepdim=True).clamp_min(1e-30), torch.ones_like(allowed))
            if ICE_BOUND_MODE == "slab":
                # v20i (2026-12-25): the cell's growth by conduction through its mean ice (h = V / A, snow likewise) at the
                # area-mean surface temperature, plus snow-ice: thin categories' large k cannot be booked as growth of
                # thick ice that conducts little (v20h + v20b ep7: Arctic net growth 145-167 km3/day vs ACCESS 89-121,
                # volume 20k -> 41k over 2005-2010 while ACCESS's fell; Spartan)
                a_sum = ext[:, A].sum(1, keepdim=True).clamp_min(1e-6)
                hc = (ext[:, V].sum(1, keepdim=True) / a_sum).clamp_min(0.05); hsc = (ext[:, S].sum(1, keepdim=True) / a_sum).clamp_min(0.0)
                ts_m = (ext[:, A] * ts_new.double()).sum(1, keepdim=True) / a_sum
                slab = a_sum * torch.relu(t_b[:, :1] - ts_m) / (hc / surface.KICE + hsc / surface.KSNO) * icep.DT / (RHO_ICE * L_FRESH)
                allowed = torch.minimum(allowed, ICE_GROW_HEADROOM * (slab * room[:, :1] + (grow_max - conduct * room).sum(1, keepdim=True)))
                factor = torch.where(grow.sum(1, keepdim=True) > allowed, allowed / grow.sum(1, keepdim=True).clamp_min(1e-30), torch.ones_like(allowed))
            elif ICE_BOUND_MODE == "adjacent":
                # v20i: each category's growth up to its own conduction room and the next thinner category's (CICE's remap
                # moves growing ice one category up), the cell total as before
                below = torch.cat([torch.zeros_like(grow_max[:, :1]), grow_max[:, :-1]], 1)
                own = ICE_GROW_HEADROOM * (grow_max + below)
                factor = torch.minimum(factor.expand_as(grow), torch.where(grow > own, own / grow.clamp_min(1e-30), torch.ones_like(grow)))
            tv = thermo[:, V] - grow * (1 - factor)
            ts_ = thermo[:, S]
            if SNOW_BOUND:
                # v19f (2026-12-24): snow comes only from snowfall (CICE: the snow's only source). The network's snow
                # tendency had no bound: 277 cells with > 33 m of snow by year 10, up to 730 m, on Ross/Ronne/Amundsen
                # front cells (v19e on v18d ep7, Spartan), and snow-ice turned it into 500-860 m of ice. The cell's
                # positive snow change in the thermodynamics may reach the snowfall on its ice this step; melt is free
                fall = (atm[:, 8:9].double() / 86400.0) * icep.DT / RHO_SNOW * ext[:, A].sum(1, keepdim=True).clamp(0, 1)
                gain = torch.relu(ts_); g_sum = gain.sum(1, keepdim=True)
                ts_ = ts_ - gain * (1 - torch.where(g_sum > fall, fall / g_sum.clamp_min(1e-30), torch.ones_like(fall)))
                # and snow-ice uses up its snow: the cell's growth past conduction (x room) is flooded snow, which takes
                # dh_s = dh_i rho_i / rho_s of snow (CICE: dhs = hstar rho_i / rho_w, dhi = hstar rho_s / rho_w)
                over = torch.relu((grow * factor).sum(1, keepdim=True) - (conduct * room).sum(1, keepdim=True))
                have_s = (ext[:, S] + ts_).clamp_min(0); h_sum = have_s.sum(1, keepdim=True)
                # growth past conduction beyond what the snow there can flood is cut (no snow-ice without snow)
                cut = torch.relu(over - h_sum * RHO_SNOW / RHO_ICE); g_kept = (grow * factor).sum(1, keepdim=True)
                tv = tv - grow * factor * torch.clamp(cut / g_kept.clamp_min(1e-30), max=1.0)
                use = (over - cut) * RHO_ICE / RHO_SNOW
                ts_ = ts_ - have_s * torch.clamp(use / h_sum.clamp_min(1e-30), max=1.0)
            thermo = torch.cat([thermo[:, A], tv, ts_], 1)
        if AREA_MELT_VOL:
            # v20n test (2026-12-25): ice area lost in the thermodynamics takes at least its share of the category's volume
            # and snow (lateral melt removes whole floes, a h together): the network's area loss without matching thinning
            # left 3-5 m remnants that survived summer and seeded the Antarctic ratchet (Spartan, v20i slab + ep7: Dec area
            # 4.0 vs ACCESS-OM2 8.8 Mkm2 at volume 21k km3)
            frac = (thermo[:, A] / ext[:, A].clamp_min(1e-6)).clamp(-1.0, 0.0)
            thermo = torch.cat([thermo[:, A], torch.minimum(thermo[:, V], ext[:, V] * frac),
                                torch.minimum(thermo[:, S], ext[:, S] * frac)], 1)
        # v18c (2026-12-24): ridging only moves what is there. The network's ridge term (volume and snow mean-removed over
        # the categories) took volume out of empty categories, and the floor below then made up the deficit as
        # 'thermodynamic' growth after the growth bound: ~0.6 m of ice a day created in the Weddell's thickest cells,
        # booked as growth, so fsalt took the columns' salt (Spartan diag/salt_budget.py CATS=1, v18b e3 day 1200-1650).
        # Now: melt cannot take more than there is; ridging takes at most what each category holds after it, gives only
        # to categories with area, and moves equal amounts out and in (both sides scaled to the smaller), so it creates
        # nothing; area ridging (not mean-removed: ridging closes area) takes at most the area there is
        thermo = torch.maximum(thermo, -ext)
        have = ext + thermo                                                          # (B, 15, N) after melt / growth
        ridge = ridge.double()
        has_area = (have[:, A] > 1e-6).double()
        parts = []
        for X in (V, S):
            neg = torch.maximum(ridge[:, X].clamp(max=0), -have[:, X])
            pos = ridge[:, X].clamp(min=0) * has_area
            out_, in_ = -neg.sum(1, keepdim=True), pos.sum(1, keepdim=True)
            moved = torch.minimum(out_, in_)
            parts.append(neg * (moved / out_.clamp_min(1e-30)) + pos * (moved / in_.clamp_min(1e-30)))
        # v18d (2026-12-24): ridging never adds area. CICE's ridging only closes area (ridges are thicker and narrower than
        # the ice they came from); v18c clipped only the area taken, so the network's positive net area ridging (+0.47 over
        # 300 days) put area on open water, 59k of ~70k cells above 15% cover by day 1200, nearly all < 5 cm thick
        # (Spartan diag/budget_v18c_area.log). Now: area taken at most what is there; area given only to categories that
        # receive volume, and never more in total than is taken
        neg_a = torch.maximum(ridge[:, A].clamp(max=0), -have[:, A])
        pos_a = ridge[:, A].clamp(min=0) * (parts[0] > 0).double()
        out_a, in_a = -neg_a.sum(1, keepdim=True), pos_a.sum(1, keepdim=True)
        pos_a = pos_a * torch.clamp(out_a / in_a.clamp_min(1e-30), max=1.0)
        ridge = torch.cat([neg_a + pos_a] + parts, 1)
        y = (ext + thermo + ridge).clamp_min(0)
        area = ice.area[None, None]
        scale = ice.to_grid((ice.tend_std[EXT].double()[None, :, None] * area).expand(B, 15, N))
        oe, on, of = ice.faces.transports(east, north, scale)
        if ICE_PRESSURE:
            # v19g (2026-12-24): ice strength, CICE's P = P* h exp(-C (1 - a)) (P* 2.75e4 N/m2, C 20, h the cell's mean
            # thickness), against the wind. Plastic ice piles until its pressure gradient balances the wind's stress,
            # dP/dx = tau (Hibler 1979's steady state; h grows ~tau x / P*, metres over hundreds of km): so ice may move
            # across a face towards stronger ice only by as much as the stress can lift P across that face,
            # factor clamp(1 - dP / (tau dx), 0, 1). v19f's transports piled ice to its 100 m bound, half the Antarctic
            # volume in cells above 30 m by year 20 (Spartan, v19f + v18d ep7 long run)
            a_c = ext[:, A].sum(1).clamp(0, 1); h_c = ext[:, V].sum(1)
            p_ice = ice.to_grid((P_STAR * h_c * torch.exp(-C_STRENGTH * (1 - a_c)))[:, None].double())[:, 0]
            wind = (atm[:, 2].double() ** 2 + atm[:, 3].double() ** 2)
            tau = ice.to_grid((RHO_AIR * CD_AIR * wind)[:, None])[:, 0]
            dx = ice.to_grid(area.double().sqrt().expand(B, 1, -1))[:, 0]
            def resist(o, dim):
                p2, t2, d2 = torch.roll(p_ice, -1, dim), torch.roll(tau, -1, dim), torch.roll(dx, -1, dim)
                lift = 0.5 * (tau + t2) * 0.5 * (dx + d2)
                up = torch.where(o[:, A].sum(1) >= 0, p2 - p_ice, p_ice - p2)           # towards the receiving side
                f = (1 - torch.relu(up) / lift.clamp_min(1e-6)).clamp(0, 1)
                return o * f[:, None]
            oe, on = resist(oe, -1), resist(on, -2)
        big = torch.full_like(scale, 1e30)
        room_in = big
        if ICE_STRENGTH:
            # v18 (2026-12-24): ice strength, a stand-in for CICE's rheology. Compact ice resists being pushed together
            # (P = P* h exp(-C (1 - a))): no net inflow of ice volume into a cell beyond ICE_H_MAX of ice per unit area.
            # The network's transports had no such limit and piled ~19 m a year into the cells that ran away
            # (Spartan diag/ice_budget.py). Outflow is untouched; area and snow are free (ridging handles the area)
            v_tot = y[:, V].sum(1, keepdim=True)
            room_v = ((ICE_H_MAX - v_tot).clamp_min(0) * area / 5.0).expand(-1, 5, -1)
            room_in = ice.to_grid(torch.cat([torch.full_like(y[:, A], 1e30), room_v, torch.full_like(y[:, S], 1e30)], 1))
        if ICE_GEOM:
            # v19d (2026-12-24): how thick moving ice can pile, from CICE's ridging and geometry, no ACCESS constants.
            # CICE ridges ice of thickness h into ridges up to 2 sqrt(Hstar h) thick (Hstar = 25 m, Lipscomb 2007), whose
            # fixed point is 4 Hstar = 100 m: no ridging builds thicker ice. And ice cannot pile deeper than the water
            # under it (draft h rho_i / rho_w <= ht): grounded ice stops. So no net inflow of ice volume into a cell past
            # min(4 Hstar, ht rho_w / rho_i) of ice per unit cell area. v18f on v18d ep7 weights piled ice to 6,800 m and
            # stopped on speed at year 15.8; v19/v19b stopped at year 6 under 18-29 m of ice on a 12 m shelf cell
            h_lim = torch.minimum(torch.full_like(self.ht.double(), 4.0 * H_STAR), self.ht.double() * RHO_W / RHO_ICE)[None, None]
            v_tot = y[:, V].sum(1, keepdim=True)
            room_v = ((h_lim - v_tot).clamp_min(0) * area / 5.0).expand(-1, 5, -1)
            # v19e (2026-12-24): and snow, which rides on the ice: a floe floods (snow turns to snow-ice) once its snow
            # passes h (rho_w - rho_i) / rho_s, so no net snow inflow past that for h_lim of ice. v19d's transports piled
            # snow without limit (220-1,415 m on Ross/Ronne front cells by year 10), and snow-ice carried it into the ice
            # past the 100 m bound (Spartan diag/ice_where.py, 1990-03-30)
            s_tot = y[:, S].sum(1, keepdim=True)
            room_s = ((h_lim * (RHO_W - RHO_ICE) / RHO_SNOW - s_tot).clamp_min(0) * area / 5.0).expand(-1, 5, -1)
            room_in = ice.to_grid(torch.cat([torch.full_like(y[:, A], 1e30), room_v, room_s], 1))
        oe, on, of, _ = ice.faces.limit(oe, on, of, room_in, ice.to_grid(y * area))
        conv = ice.at_ocean(ice.faces.converge(oe, on, of)) / area
        ext_new = (y + conv).clamp_min(0)
        if ICE_GEOM:
            # v19d: and no category thicker than ridging builds (4 Hstar): its area is at least V / (4 Hstar). Ice the
            # network squeezed into a sliver (v18f run: 6,791 m in a tiny-area cell) spreads back, volume kept
            a_floor = ext_new[:, V] / (4.0 * H_STAR)
            ext_new = torch.cat([torch.maximum(ext_new[:, A], a_floor), ext_new[:, 5:]], 1)
        total = ext_new[:, A].sum(1, keepdim=True)
        ext_new = torch.cat([ext_new[:, A] / total.clamp_min(1.0), ext_new[:, 5:]], 1)
        ext_new = rebin(ext_new)
        # CICE's zap_small_areas: what is left in a cell without ice area goes to the ocean, as melt (in thermo, so the
        # fresh water and salt fluxes below carry it)
        gone = torch.where(ext_new[:, A].sum(1, keepdim=True) < AREA_ZAP, ext_new, torch.zeros_like(ext_new))
        # v18f (2026-12-24): and per category, area with almost no ice under it (thinner than H_ZAP; CICE's zap_small_areas
        # works per category too). Trained weights wobble into spreading area without volume: v18d epoch 5's free run had
        # 5,300-5,600 cells above 15% cover with h < 5 cm by day 1200 (ACCESS ~0; Spartan diag/v18d_ep5.report)
        thin = (ext_new[:, A] > 0) & (ext_new[:, V] < H_ZAP * ext_new[:, A])                        # (B, 5, N)
        thin3 = torch.cat([thin, thin, thin], 1)
        gone = torch.where(thin3 & (gone == 0), ext_new, gone)
        ext_new, thermo = ext_new - gone, thermo - gone
        rest = cur[:, 15:] + o[:, 60:63] * ts[:, 15:]
        if True:
            cover = ext[:, A].sum(1); ts_mean = ((ts_new * ext[:, A].detach()).sum(1) / cover.detach().clamp_min(1e-6)).float()
            rest = torch.cat([torch.where(cover > 1e-3, ts_mean, rest[:, 0])[:, None], rest[:, 1:]], 1)
        new = torch.cat([ext_new.float(), rest], 1)
        thermo_v = thermo[:, V].sum(1)
        pred_flux = o[:, 63:] * ice.flux_std[icep.PRED_FLUX][None, :, None]
        fsalt = (icep.FSALT_PER_GROWTH * thermo_v / icep.DT).float()
        # fresh water to the ocean from the ice's own mass budget (v4, 2026-12-16): the precipitation on the ice minus
        # what the ice and snow kept, rho_i dV_ice + rho_s dV_snow of the thermodynamics (snowfall stays on the ice as
        # snow; melt leaves as water). CICE's fresh_ai: 0.917 (melt - growth) + 0.33 melts + rain aice, 98-99%
        # (exact/fresh.py). Sublimation is not in the atmosphere data and is left out (small)
        a_start = cur[:, A].sum(1).double().clamp(0, 1)
        precip = (atm[:, 7].double() + atm[:, 8].double()) / 86400.0                         # kg/m2/s
        fresh = (precip * a_start - (RHO_ICE * thermo_v + RHO_SNOW * thermo[:, S].sum(1)) / icep.DT).float()
        flux = torch.stack([fresh, fsalt, pred_flux[:, 1], pred_flux[:, 2], pred_flux[:, 3], pred_flux[:, 4]], 1)
        dyn = ext_new.double() - ext - thermo
        split = torch.stack([thermo_v, dyn[:, V].sum(1), thermo[:, A].sum(1), dyn[:, A].sum(1)], 1).float()
        return new, flux, split

    # -----------------------------------------------------------------------------------------------------
    def _ocean(self, last2, eta2, forcing_z, steps, fluxes, top_mass, noise, shift, mean_all, std_all, mean_b, std_b,
               flux_mean_all, frazil_prev, ice_area, fast_eta, ice_uv, ice_corner, f_ice, runoff):
        """the ocean's step: the network's change of SST, SSS, u, v and eta and its transports of heat and salt, with the
        step's surface fluxes -> the state (B, 7, H, W) z (eta the last), the frazil heat (B, N) W/m2"""
        step = self.step
        c = step.coupler
        latest = last2[:, -6:]
        # v20a (2026-12-24): the network sees the state in fixed scales (FixedNormalisation: per variable and depth
        # class, no per-cell or per-day climatology) and the fixed geography (depth, Coriolis, cell size).
        # v20 full (2026-12-24): ACCESS-OM2's climatology is no longer used in the step at all (v20a still used it for the
        # prescribed column term, the dilution's and the river mixing's means, SST/SSS/eta's climatological change)
        x = torch.cat([last2, forcing_z, eta2.to(last2.dtype), self.geo_g.expand(last2.shape[0], -1, -1, -1).to(last2.dtype),
                       noise.to(last2.dtype)], 1)
        output = step.network(x, c.mask, shift).float()
        # v11b: whatever the network gives, the step goes on from finite numbers (a wild network's own activations
        # overflowed after 17 days, smoke_v11b_wild.py): non-finite outputs read as no change, the rest at most
        # OUT_MAX typical steps' changes (every bound downstream then applies)
        output = torch.nan_to_num(output, nan=0.0, posinf=0.0, neginf=0.0).clamp(-OUT_MAX, OUT_MAX)
        scale = c.normalisation.tendency_std.to(latest.dtype)[None, :, None, None]
        stepped = latest + scale * output[:, :6]
        # SST, SSS: the network's change, the surface fluxes over the mixed layer, and the freezing point
        # v20 full (2026-12-24): no climatological change added (v20a's explicit one): the network's change and the full
        # surface fluxes are the whole of it, so the season comes from the atmosphere
        sst, sss = (c.at_ocean(stepped[:, [v]]).double()[:, 0] * std_all[:, v] + mean_all[:, v] for v in (2, 3))
        # v20 full (2026-12-24): the mixed layer's depth from the network, not ACCESS-OM2's monthly climatology
        # (step.surface_depth): h = H_MIX0 exp(o_h) within MOM's top cell (2.3035 m) and the column's depth. H_MIX0 = 30 m is a
        # typical mixed layer (a design choice), where an output near 0 starts
        o_h = c.at_ocean(output[:, 10:11]).double()[:, 0].clamp(-6.0, 6.0)
        h = torch.minimum(torch.maximum(H_MIX0 * torch.exp(o_h), torch.full_like(o_h, DZT0_MOM)), self.ht.double()[None].clamp_min(DZT0_MOM))
        # v20c (2026-12-25): the wind stirs the layer at least to the Ekman depth 0.4 u* / |f| (u* = sqrt(|tau| / rho0)),
        # within the column; |f| no less than at 30 deg, as the tropical thermocline caps wind stirring well above the
        # equatorial Ekman depth (u* 1 cm/s: 55 m at 30 deg and below, 29 m at 75 deg). v20b epoch 2 let h sit at the 2.3 m top cell under the full summer
        # heating: SST 50-73 C in a few cells (Spartan, v20b_t2)
        u_star = (fluxes[:, 2].double() ** 2 + fluxes[:, 3].double() ** 2 + 1e-12).sqrt().div(nat.RHO0).sqrt()   # v20e: + 1e-12, sqrt's gradient at 0 is infinite (v20d's ice gradient NaN)
        f_abs = (self.geo[1].double().abs() * 1e-4).clamp_min(2 * 7.292e-5 * math.sin(math.radians(30.0)))[None]
        h_stir = torch.minimum(0.4 * u_star / f_abs, self.ht.double()[None].clamp_min(DZT0_MOM))
        if STIR:
            h = torch.maximum(h, h_stir)
        # v20d (2026-12-25): estuarine mixing where rivers enter. MOM mixes runoff down (river_diffuse) and ACCESS-OM2's
        # river-mouth cells are 10-40 m shelf columns: there the layer is the whole column (h = ht) and starts from the
        # column's mean, so river water leaves by the column's transports. Geometry and forcing only. Every v20b hot spot
        # was a river mouth with h at the 2.3 m floor: Amazon 55-700 C (epoch 3 non-finite on day 526), Congo, Orinoco,
        # the Baltic (Spartan)
        # v20m (2026-12-25): off by default (MOUTH_RESET). JRA55-do's runoff reaches ~4,000 coastal cells (Antarctic and
        # Greenland calving and basal melt all round the coasts, many hundreds of m deep), and setting their SST/SSS to the
        # column mean every step overrode ACCESS-OM2 there: day-1 SST error 4.95 against 0.26 without it (z; v20h ep4 on
        # ACCESS-OM2 states; Spartan guard_test.py). The river hot spots it was for were the missing virtual heat (v20g)
        mouth = (runoff > 0) & MOUTH_RESET
        h = torch.where(mouth, self.ht.double()[None].clamp_min(DZT0_MOM).expand_as(h), h)
        # v20e (2026-12-25): where the mixed layer reaches the bottom (h = ht: river mouths, and shallow shelf cells the
        # wind stirs to the floor) the surface IS the column: SST/SSS start from the column's mean, so the bulk cooling
        # sees the column's heat. v20d let a 12 m Persian Gulf column (h = ht) and its surface drift apart; the column
        # heated, rule 1 handed it up (SST 97 C, non-finite day 2361-2365 on two sets of weights; Spartan)
        if SHALLOW_RESET:
            mouth = mouth | (h >= self.ht.double()[None].clamp_min(DZT0_MOM) - 1e-6)
        if SMOKE_H is not None:       # smoke_v20b.py, eager only (None when compiled)
            SMOKE_H.append(h.detach())
        sss = sss.clamp_min(0.0)
        sst = torch.maximum(sst, nat.FREEZING_SLOPE * sss)
        if SST_SOURCE:
            # v19h (2026-12-24): heat flows from warm to cold. Apart from the surface fluxes (added below), the network's
            # change of SST stands for transport and mixing, which can bring water only as warm as its source: the cell's
            # own start, its ocean neighbours' SST, or the water below (the column's mean). So the network may not warm a
            # cell past the warmest of those. One-sided (cooling is free: upwelling, mixing with cold water). v11's two-
            # sided neighbour clamp cut real changes; this one only stops heat from nothing: v19d-trained epochs 1 and 5
            # warmed ice-covered Weddell top cells to 57 C, with no sink under the ice, and went non-finite (Spartan)
            sst0 = (c.at_ocean(latest[:, 2:3]).double()[:, 0] * std_b[:, 2] + mean_b[:, 2])
            t_col0 = (c.at_ocean(latest[:, 0:1]).double()[:, 0] * std_b[:, 0] + mean_b[:, 0]) / (nat.CP0 * nat.RHO0 * self.ht)
            _, warmest = self.local_range(sst0[:, None])
            # v20 full (2026-12-24): rule 1 only. v19h's allowance for the climatological surface heating (Q_clim over h) was
            # there because only the fluxes' departure was applied explicitly; now the full fluxes are, below
            # v20d (2026-12-25): and advection replaces at most the Courant fraction |u| dt / dx of a cell a step, so the
            # network may warm a cell towards its warmest neighbour by at most that share of the gap (two adjacent hot cells
            # could warm each other to the other's start every step: Spartan, v20b river mouths)
            speed = ((c.at_ocean(latest[:, 4:6]).double() * std_b[:, 4:6] + mean_b[:, 4:6]).pow(2).sum(1) + 1e-12).sqrt()   # v20e: + 1e-12 (NaN gradient at rest)
            courant = (speed * nat.STEP_SECONDS / c.cell_area.double().sqrt()[None]).clamp(0.0, 1.0)
            if not COURANT_CAP:
                courant = torch.ones_like(courant)
            reach = sst0 + courant * torch.relu(warmest[:, 0] - sst0)
            sst = torch.minimum(sst, torch.maximum(reach, t_col0))
        # v11 (2026-12-20): stability by construction, nothing from the data. The network's own change of SST and SSS may
        # not take a cell outside the range its own and its ocean neighbours' values had at the start of the step (a
        # discrete maximum principle); the surface fluxes and the mixing below then act on that. So no cell can run away
        # by the network alone: v10's runs died at single cells whose SST or salt the network pushed step after step
        # v11c (2026-12-20): no clamp of SST / SSS to the neighbours' range (v11, v11b): SST changes by vertical mixing
        # and upwelling as well as by transport, so the range is no bound on it; it cut 10% of cell-steps at epoch 3 and
        # 26% by 18 (ACCESS-OM2 leaves it in ~1%), the clamped cells got no gradient and both v11b runs degraded from
        # epoch 14 (joint_v11b_diag/act_test.py, grad_test.py)
        month = (torch.remainder(steps.double() / nat.STEPS_PER_DAY, 365.2425) / (365.2425 / 12)).long().clamp(0, 11)
        # v20 full (2026-12-24): the FULL surface fluxes over the mixed layer h (not their departure from ACCESS-OM2's
        # climatology): dT = (Q - cp0 T F) / (rho0 cp0 h), dS = (salt - S F) / (rho0 h), Q with the heat the water brings
        # (cp0 SST F, runoff included: _core). The fitted surface-column relaxations (colmix.pt, surface_mixing_v7.pt,
        # sst_mix2.pt), the salt-flux depth (salt_rate), the pull and the river-mouth climatological mixing are gone: the
        # network's own SST/SSS change carries the exchange with the water below, with convection (below) as guardrail
        heat, salt = fluxes[:, 0].double(), fluxes[:, 4].double()
        water = fluxes[:, 1].double()
        t_col_m = (c.at_ocean(latest[:, 0:1]).double()[:, 0] * std_b[:, 0] + mean_b[:, 0]) / (nat.CP0 * nat.RHO0 * self.ht)
        s_col_m = (c.at_ocean(latest[:, 1:2]).double()[:, 0] * std_b[:, 1] + mean_b[:, 1]) / (nat.RHO0 * self.ht)
        sst, sss = torch.where(mouth, t_col_m, sst), torch.where(mouth, s_col_m, sss)
        sst = sst + nat.STEP_SECONDS * (heat / CP0_MOM - sst * water) / (nat.RHO0 * h)
        if SURF_FW_MEAN0:
            # v20j (2026-12-25): the fixed volume takes no net water, so the surface is diluted only by the step's water
            # less its global (area) mean, as the column's virtual salt and eta already are. Without it the forcing's net
            # water (JRA55-do P - E + runoff is not balanced) freshened every surface layer at S F_mean / (rho0 h):
            # -0.5 psu/decade global SSS whatever the ice did (v20i + v20b ep7, three ice bounds; Spartan)
            area_ = c.cell_area.double()
            water_s = water - (water * area_).sum(-1, keepdim=True) / area_.sum()
        else:
            water_s = water
        sss = sss + nat.STEP_SECONDS * (salt - sss * water_s) / (nat.RHO0 * h)
        t_column = (c.at_ocean(latest[:, 0:1]).double()[:, 0] * std_b[:, 0] + mean_b[:, 0]) / (nat.CP0 * nat.RHO0 * self.ht)
        s_col = (c.at_ocean(latest[:, 1:2]).double()[:, 0] * std_b[:, 1] + mean_b[:, 1]) / (nat.RHO0 * self.ht)
        if ENTRAIN_DEEPEN:
            # v20n test (2026-12-25): entrainment on deepening. When the layer deepens past its tracked depth h0 it takes
            # in the water just below it, whose mean is what the column holds beyond the layer:
            # X_below = (X_col ht - X h0) / (ht - h0); X <- (h0 X + (h - h0) X_below) / h. Convex, column unchanged.
            # The tracked depth follows a shoaling layer with a 1-day e-folding (restratification), so step-to-step jitter
            # of the network's h does not entrain repeatedly. Antarctic late-winter growth did not shut off: CDW heat never
            # reached the ice (Spartan, v20i slab + ep7: Aug-Oct growth 0.4-0.8 cm/day vs ACCESS-OM2 0.07-0.5)
            depth_e = self.ht.double()[None].clamp_min(DZT0_MOM)
            h0 = torch.where(self.h_track < 0, h, self.h_track).clamp(max=depth_e)
            t_ce = (c.at_ocean(latest[:, 0:1]).double()[:, 0] * std_b[:, 0] + mean_b[:, 0]) / (nat.CP0 * nat.RHO0 * self.ht)
            s_ce = (c.at_ocean(latest[:, 1:2]).double()[:, 0] * std_b[:, 1] + mean_b[:, 1]) / (nat.RHO0 * self.ht)
            room_b = (depth_e - h0).clamp_min(1e-3)
            t_bl = ((t_ce * depth_e - sst * h0) / room_b)
            s_bl = ((s_ce * depth_e - sss * h0) / room_b).clamp_min(0.0)
            deep = torch.relu(torch.minimum(h, depth_e) - h0) * (depth_e - h0 > 1e-3).double()
            sst = (h0 * sst + deep * t_bl) / (h0 + deep)
            sss = (h0 * sss + deep * s_bl) / (h0 + deep)
            relax = math.exp(-nat.STEP_SECONDS / 86400.0)
            self.h_track.copy_(torch.where(h >= h0, h, h + (h0 - h) * relax)[:1])
        if ENTRAIN:
            # v20c (2026-12-25): wind-driven entrainment (Kraus & Turner 1967, Niiler & Kraus 1977): the wind's turbulence
            # draws the water below into a light surface layer at w_e = 2 m u*^3 / (h g'), g' the layer's buoyancy over the
            # water below (its column's mean, as convection uses; same linear equation of state), m = 0.5 (Davis et al. 1981).
            # Implicit, convex: bounded by construction, column budget untouched. A light surface had no sink but the
            # network: v20b epoch 2's surface pulled 0.8 psu fresher than ACCESS-OM2 in 10 years, its column flat (Spartan)
            ts_e, tr_e = sst.clamp(-2.0, 32.0), t_column.clamp(-2.0, 32.0)
            light = 1e-5 * (5.0 * (ts_e - tr_e) + 0.45 * (ts_e * ts_e - tr_e * tr_e)) - 7.6e-4 * (sss - s_col)   # drho/rho0
            g_red = 9.81 * light.clamp_min(1e-5)
            r_e = nat.STEP_SECONDS * 2.0 * KT_M * u_star ** 3 / (h * h * g_red)
            sst = (sst + r_e * t_column) / (1 + r_e)
            sss = (sss + r_e * s_col) / (1 + r_e)
        if CONV_RATE > 0:
            # v18e (2026-12-24): convection: where the surface is denser than its column's mean water (linear equation of
            # state, alpha of T integrated between the two temperatures, alpha = 1e-5 (5 + 0.9 T)), it is statically
            # unstable and mixes down, at CONV_RATE per day per psu of density excess, implicit. v20 full: towards the
            # column's mean itself (v18e went to the mean + ACCESS-OM2's usual monthly gap, col_gap)
            ts_, tr_ = sst.clamp(-2.0, 32.0), t_column.clamp(-2.0, 32.0)
            thermal = 1e-5 * (5.0 * (ts_ - tr_) + 0.45 * (ts_ * ts_ - tr_ * tr_)) / 7.6e-4
            excess = (sss - s_col) - thermal - CONV_DEADZONE
            r_c = CONV_RATE * excess.clamp(0.0, 50.0) * (nat.STEP_SECONDS / 86400.0)
            sss = (sss + r_c * s_col) / (1 + r_c)
            sst = (sst + r_c * t_column) / (1 + r_c)
        sss = sss.clamp_min(0.0)                     # no water has less than no salt
        # v20h (2026-12-25): the mixed layer is part of its column, so the water below it (ht - h) can be no colder than its
        # freezing point and hold no less than no salt: SST <= T_f + (T_col - T_f) ht / h, SSS <= S_col ht / h (T_f at the
        # column's salinity). Energy and salt consistency, no constant from data. A 150 m Strait of Sicily column sat at
        # its freezing floor under full ice while its own SST read 33-50 C for 2+ years: the uncapped melt from that SST
        # drained the column, the floor's frazil regrew the ice (v20g + v20b ep7, day 2880+; Spartan)
        if LAYER_IN_COLUMN:
            depth = self.ht.double()[None].clamp_min(DZT0_MOM)
            tf_col = nat.FREEZING_SLOPE * s_col.clamp_min(0.0)
            # v20m (2026-12-25): never below the step's start value: with the network's free h near ht the bound read
            # SST <= T_col, SSS <= S_col and cut ACCESS-OM2's ordinary stratified shelves (day-1 SSS error .361 against
            # .207 without it; Spartan guard_test.py round 2). It stops growth past what the column holds, no more
            sst_st = c.at_ocean(latest[:, 2:3]).double()[:, 0] * std_b[:, 2] + mean_b[:, 2]
            sss_st = c.at_ocean(latest[:, 3:4]).double()[:, 0] * std_b[:, 3] + mean_b[:, 3]
            sst = torch.minimum(sst, torch.maximum(tf_col + (t_column - tf_col) * depth / h, sst_st))
            sss = torch.minimum(sss, torch.maximum(s_col.clamp_min(0.0) * depth / h, sss_st))
        # v11d (2026-12-20): the surface is the column's top, so it stays within a fixed envelope of the column's mean
        # (the step before's, which the transport limiter bounds): SST <= T_column + 30 C, SSS <= S_column + 10 (the
        # freezing point below SST, 0 below SSS). Global constants, no cell's own fit: ACCESS-OM2 1970-2003 (daily) has
        # SST - T_column in -7.2..+28.5 C (warm surface on a cold deep column) and SSS - S_column in -21..+8.3
        # (joint_v11d_proto/sst_gap_stats.py, sss_gap_stats.py), so it never acts on anything ACCESS-OM2 does; it keeps
        # the surface from running away alone: v11c's SST at the Arctic fold reached 5,800 ranges, then the ice network
        # was given it and went non-finite
        s_column = (c.at_ocean(latest[:, 1:2]).double()[:, 0] * std_b[:, 1] + mean_b[:, 1]) / (nat.RHO0 * self.ht)
        if ENVELOPE:    # v19: off by default (constants from ACCESS-OM2's ranges); convection mixes a dense salty surface
            sst = torch.minimum(sst, t_column + SST_ABOVE)
            sss = torch.minimum(sss, s_column + SSS_ABOVE)
        # v20 full (2026-12-24): the surface's supercooling freezes frazil over the depth the fluxes cooled, h (v19j's cold
        # frazil, Spartan's catch: over the top cell only 10-20% of the heat was kept). The v11d floor above acts on the
        # network's own change before the fluxes, so flux-driven supercooling reaches this line and forms frazil; no
        # climatological cold-frazil term is needed
        frazil = torch.relu(nat.FREEZING_SLOPE * sss - sst) * nat.CP0 * nat.RHO0 * h / nat.STEP_SECONDS
        sst = torch.maximum(sst, nat.FREEZING_SLOPE * sss)
        sst_z = c.to_grid(((sst - mean_all[:, 2]) / std_all[:, 2])[:, None].to(stepped.dtype))
        sss_z = c.to_grid(((sss - mean_all[:, 3]) / std_all[:, 3])[:, None].to(stepped.dtype))
        # the columns' heat and salt: the surface fluxes and the network's transports between cells. MOM's frazil heats
        # the column in the step that makes it: this step's, not the step before's that the coupler's heat carries
        mean, std = mean_all[:, nat.COLUMNS].double(), std_all[:, nat.COLUMNS].double()
        mean_before, std_before = mean_b[:, nat.COLUMNS].double(), std_b[:, nat.COLUMNS].double()
        col_fluxes = fluxes[:, nat.COLUMN_FLUXES]
        col_fluxes = torch.cat([col_fluxes[:, :1] + (frazil - frazil_prev.double())[:, None], col_fluxes[:, 1:]], 1)
        # v20 full (2026-12-24): no prescribed part. The column changes by the full surface fluxes, the virtual salt and the
        # network's transports only: ACCESS-OM2's climatological column change (and the river mouths' share of it) is gone
        cell_scale = TRANSPORT_GAIN * c.normalisation.tendency_std[nat.COLUMNS].double()[None, :, None] * std * c.cell_area.double()
        before = c.at_ocean(latest[:, nat.COLUMNS]).double() * std_before + mean_before
        # the network's transports, limited only by what is physically impossible (2026-12-18): no cell may send its
        # neighbours more salt than it has, or so much heat that its mean temperature goes below the freezing point of
        # its mean salinity (ACCESS-OM2 breaks neither, 1970-2003: joint/figs/bound_check.py). No upper bound, nothing from
        # the data. Zalesak's limiter (FaceTransport.limit), so the totals are kept; in v8's free runs 12 m cells by
        # the Yenisei went to -30 psu and -60 C before their currents ran away
        area = c.cell_area.double()
        base = before + nat.STEP_SECONDS * col_fluxes.double()
        mass = nat.RHO0 * self.ht.double()
        if VIRTUAL_SALT:
            # v19f (2026-12-24): the column's volume is fixed, so the water the ice gives or takes must change its salinity
            # as a virtual salt flux, -S_col F (MOM5's real fresh water changes the volume instead). Without it melt added
            # the ice's 5 psu of salt but no water, growth took it but left the water: the signs of salinity's answer to
            # the ice were reversed. ~100 m of ice piled on a 12 m Ronne-front cell melted in a month and took the column
            # from 30 to 59 psu (Spartan diag/cell_budget_v19b.log). The ice's water only: precipitation and rivers are
            # MOM's own volume changes, in the climatological part
            # v20 full (2026-12-24): there is no climatological part now, so ALL the step's water (precipitation less
            # evaporation, runoff, the ice's) dilutes the column, -S_col F, as a rigid-lid model's virtual salt. Its global
            # (area) mean is taken out, so the total salt is kept whatever the forcing's net water (the volume is fixed)
            s_vs = (before[:, 1] / mass).clamp_min(0)
            vs = s_vs * fluxes[:, 1].double()
            vs = vs - (vs * area).sum(-1, keepdim=True) / area.sum()
            # v20g (2026-12-25): and heat's twin. The fluxes bring the water's heat (cp0 SST F, runoff included: _core) but
            # the fixed volume gets no water, so it must also lose the heat the same water carries at the column's mean,
            # cp0 T_col F (global mean out, so only real surface fluxes change the total). Without it a 12 m Amazon-plume
            # column under F ~ 0.05 kg/m2/s grew exponentially at F / (rho0 ht) ~ 0.35/day, 35 -> 83 C in 20 days: every
            # v20 river hot spot (Spartan, HOT line, v20f + v20b ep7)
            t_vh = (before[:, 0] / (nat.CP0 * mass))
            vh = nat.CP0 * t_vh * fluxes[:, 1].double()
            vh = vh - (vh * area).sum(-1, keepdim=True) / area.sum()
            base = torch.cat([(base[:, 0] - nat.STEP_SECONDS * vh)[:, None], (base[:, 1] - nat.STEP_SECONDS * vs)[:, None]], 1)
        # 0.1 C below it: deep water freezes colder (pressure), and ACCESS-OM2's column means go up to 0.03 C below it
        lowest_heat = nat.CP0 * mass * (nat.FREEZING_SLOPE * (base[:, 1] / mass).clamp_min(0) - 0.1)
        lowest = torch.stack([lowest_heat, torch.zeros_like(lowest_heat)], 1)
        # v11 (2026-12-20): and no column's mean temperature or salinity may leave the range of its own and its ocean
        # neighbours' (after the surface fluxes and the prescribed part): the transports only mix what is there, as a
        # monotone scheme does. ACCESS-OM2 itself keeps to this in 95.5% of its 1.5-h steps and misses by at most 0.12 C,
        # 0.02 psu in the rest (joint_v11/proto_bounds.py, 1970-01 and -07); the conservation is FaceTransport's own
        means = base / torch.stack([nat.CP0 * mass, mass], 0)[None]
        lo, hi = self.local_range(means)
        lo_content = lo * torch.stack([nat.CP0 * mass, mass], 0)[None]
        hi_content = hi * torch.stack([nat.CP0 * mass, mass], 0)[None]
        room_down = c.to_grid(((base - torch.maximum(lowest, lo_content)) * area).clamp_min(0))
        room_up = c.to_grid(((hi_content - base) * area).clamp_min(0))
        oe, on, of = step.faces.transports(output[:, nat.COLUMNS], output[:, nat.FACES], c.to_grid(cell_scale))
        oe, on, of, _ = step.faces.limit(oe, on, of, room_up, room_down)
        transported = step.faces.converge(oe, on, of)
        column = base + c.at_ocean(transported) / area
        # MOM's frazil for the whole column (2026-12-18): where the column's own update (the fixed climatology part
        # included) would take its mean temperature below freezing, the shortfall freezes new ice instead, as MOM's frazil
        # does: the column keeps the heat, the ice model gets it as frazil (next step's frzmlt), so the total is kept. The
        # bound above only limits the network's transports; v9's 12 m Mekong cell sat 2 C below freezing (-0.18 GJ/m2
        # against ACCESS-OM2's +1.48) under the climatology part's constant cooling (research/joint_v10/heat_budget.py)
        # (v15f: heat and salt apart from here to the output, not stacked and cut again: the compiled step gave v15's column
        # heat wrong on its first step, 103 against 1.08, eager right; gcmp.py)
        short = torch.relu(lowest_heat - column[:, 0])
        warm = column[:, 0] + short
        frazil = frazil + short / nat.STEP_SECONDS
        # v11d (2026-12-20): no column has less than no salt. The prescribed part (the climatology's change, its global
        # mean taken out) keeps removing salt at its usual rate whatever the column holds: a wild network's fresh
        # 12-18 m columns lost 0.01-0.03 psu a step that way and went to -13 in 30 days (joint_v11d_trace/trace.py).
        # The deficit is taken from every column of the ocean in proportion to its salt (~1e-9 of it), so the total is
        # kept exactly, as the prescribed part's own redistribution is (positivity, as any ocean model's tracers keep)
        # (v11e: written so; v11d's equivalent stack / keepdim form was compiled wrongly by torch.compile for one member
        # together with the SST / SSS envelope: SST 8.75e5 C on the second step of every pool run, eager correct;
        # joint_v11d_dbg/pool_dbg_gpu.py)
        salt = column[:, 1]
        deficit = (salt.clamp(max=0.0) * area).sum(-1)
        total = (salt.clamp(min=0.0) * area).sum(-1)
        factor = 1.0 + deficit / total.clamp(min=1e-30)
        fresh = salt.clamp(min=0.0) * factor[:, None]
        columns_z = torch.cat([c.to_grid(((x[:, None] - mean[:, q:q + 1]) / std[:, q:q + 1]).to(stepped.dtype)) for q, x in enumerate((warm, fresh))], 1)
        # u, v at MOM's wet corners
        uv = c.at_ocean(stepped[:, 4:]).double() * std_all[:, 4:6].double() + mean_all[:, 4:6].double()
        uv = uv * self.umask
        # v12 (2026-12-21): the sea floor's friction, MOM5's quadratic bottom drag (ocean_bbc.F90; this run's namelist):
        # du/dt = -(Cd / depth) sqrt(|u|^2 + uresidual^2) u, implicit in time (as bmf_implicit). The currents are the
        # network's, with nothing to slow them: 398 of 409 of v11e-g's pool runs (epochs 7-12) ended on u or v, half of
        # them in 8 cells 12-34 m deep on the Arctic shelves, at 1-3.5 m/s (ACCESS-OM2 < 0.2). The surface current stands
        # for the column's: right for shallow water, where it matters; in deep water the term is ~0
        drag = nat.STEP_SECONDS * self.drag_over_depth * torch.sqrt((uv * uv).sum(1) + U_RESIDUAL ** 2)
        uv = uv / (1.0 + drag)[:, None]
        # v14 (2026-12-22): the ice's friction on the water under it, CICE's own drag law (ice_ocean_stress: rhow dragio aiu |du| du)
        # on the surface current, implicit in time, over ICE_LAYER of water. The network only sees that stress as an input, so nothing made it
        # slow the current: off Antarctica one went from 1.4 to 5.7 m/s in hours, the stress to 150 N/m2 (ACCESS-OM2's largest ~6)
        away = uv - ice_uv
        rub = nat.STEP_SECONDS * RHO_W * DRAGIO * ice_corner / (nat.RHO0 * torch.clamp(self.ht, max=ICE_LAYER)) * torch.sqrt((away * away).sum(1) + 1e-12)
        uv = (uv + rub[:, None] * ice_uv) / (1.0 + rub)[:, None] * self.umask
        # v16c (2026-12-22): MOM5's horizontal friction, Laplacian + biharmonic, with ACCESS-OM2's own settings (friction.py).
        # Nothing else damped grid-scale current noise: the v16 free run's Arctic currents went to cell-to-cell noise > 10
        # typical departures by year 3, then the Antarctic shelves followed
        g_ = c.to_grid(uv)
        fu_, fv_ = self.hfric(g_[:, 0], g_[:, 1], month)
        uv = c.at_ocean(torch.stack([fu_, fv_], 1)) * self.umask
        # v11 (2026-12-20): a current's speed may not exceed the fastest of its own and its neighbours' at the start of the
        # step plus what the step's wind stress can add to MOM's top cell (dt |tau| / (rho0 dz1)), nor what the grid can
        # carry in a step (half a cell's width per step, the CFL limit): currents can still be wrong, never run away
        # v11c: the CFL limit alone (as MOM5's velocity truncation); v11's 'fastest neighbour + the wind's push' has no
        # model parallel and acted on 0.4% of cell-steps at epoch 3, 14% by epoch 18 (ACCESS-OM2: 0.05-0.1%)
        # v16e (2026-12-23): the CFL cap is applied once, in forward, after the balanced part is added (v16d capped here
        # and again there; the second cap came in with v16d's gradient blow-ups)
        uv_z = c.to_grid(((uv - mean_all[:, 4:6].double()) / std_all[:, 4:6].double()).to(stepped.dtype))
        # v11b (2026-12-20): sea level in flux form, as the columns: the network moves water between neighbours across the
        # faces (FaceTransport, the fold included), so the ocean's volume changes only by the prescribed part (the change
        # of eta's fitted mean); the transports limited so no column is drained below half its depth. With the total fixed
        # and every cell bounded below, none can run away. (A neighbourhood range, as for SST, would not do: ACCESS-OM2's
        # eta leaves it in 12-23% of shallow cells' steps, by up to 0.77 m, joint_v11/proto_eta_uv.py.) v11's pool runs
        # ended at eta by the fold, (298-299, 20 / 337), with one NaN
        em_b, es_b = self.eta_norm.stats(steps - 1)
        em_n, es_n = self.eta_norm.stats(steps)
        eta_before = c.at_ocean(eta2[:, 1:2]).double()[:, 0] * es_b + em_b
        # v20 full (2026-12-24): no climatological change of eta (ACCESS-OM2's fitted mean, v20a's ce_n - ce_b). Sea level
        # changes by the network's transports, by the step's water as MOM's does (F / rho0: rivers raise their mouths,
        # evaporation lowers the subtropics), its global mean taken out as for the virtual salt (the volume is fixed), and
        # by gravity (forward: baro on the full wind stress)
        wet_ = fluxes[:, 1].double() / nat.RHO0
        wet_ = wet_ - (wet_ * area).sum(-1, keepdim=True) / area.sum()
        # v20k (2026-12-25): no local freshwater on sea level. The fast barotropic waves spread a local mass change over the
        # basin within days, far faster than the network's transports can move it: with F applied locally the trade-wind
        # evaporation zones fell ~0.7-1 m/yr to the -10 m cap (SE Atlantic, SE Pacific; 9,000 cells below -2 m by year 10),
        # the wet regions rose to +10 m, and the caps' unequal clipping drifted the global mean (all v20 builds, any
        # weights; Spartan). F's global mean is already out, so sea level now changes by transports and gravity alone;
        # salinity keeps the full local F (virtual salt, surface dilution)
        # v20l (2026-12-25): written as a factor, not a branch: with `eta_base = eta_before` the compiled step's sea level
        # left the eager one by 2 (normalised) on the first step and 8.4 by the fourth (gcmp, B 32); eta_before is a slice
        # of the step's input, and the alias seems to be what torch.compile mishandles
        eta_base = eta_before + nat.STEP_SECONDS * wet_ * (1.0 if ETA_LOCAL_FW else 0.0)
        eta_scale = c.to_grid((self.eta_norm.tend * es_n * area)[:, None])
        ee, en, ef = step.faces.transports(output[:, 8:9], output[:, 9:10], eta_scale)
        # v13 (2026-12-21): MOM5's smoothing of sea level (smooth_eta_t_laplacian, vel_micom_lap 0.05 m/s, both on in this
        # run): on its B grid gravity does not see a checkerboard, so MOM diffuses it away; nor does anything here. 16 of
        # v12's first 17 runs lost to sea level went at one cell on a shelf (19-206 m deep), 1.5-5.6 m within a week, the
        # mean around it ~0. Water moved across faces, from the step before's eta (as MOM's taum1), so the volume is kept.
        # v14: of the slow part only (the fast part is smoothed in baro.py). v20 full: of all of sea level's slow part, not
        # its departure from ACCESS-OM2's fitted mean
        a_ = c.to_grid((eta_before - fast_eta)[:, None])
        ee = ee + self.smooth_e * (a_ - torch.roll(a_, -1, -1))
        en = en + self.smooth_n * (a_ - torch.roll(a_, -1, -2))
        ef = ef + self.smooth_f * (a_[:, :, -1] - a_[:, :, -1].flip(-1))
        # and both ways: within +-min(ht / 2, ETA_MAX) (ETA_MAX 10 m: above the highest storm surges recorded, ~8.5 m;
        # ACCESS-OM2's eta spans about -2..+1.5 m). With conservation alone a wild network piled 1,357 m into one cell
        # (joint_v11b/smoke_v11b_wild.py). The limiter keeps the transports within it; the final clamp the prescribed part
        cap = torch.clamp(0.5 * self.ht, max=ETA_MAX)
        room_up = c.to_grid(((cap - eta_base) * area).clamp_min(0)[:, None])
        room_dn = c.to_grid(((eta_base + cap) * area).clamp_min(0)[:, None])
        ee, en, ef, _ = step.faces.limit(ee, en, ef, room_up, room_dn)
        moved = c.at_ocean(step.faces.converge(ee, en, ef))[:, 0] / area
        eta_new = eta_base + moved
        eta_new = torch.minimum(torch.maximum(eta_new, -cap), cap)
        eta_z = c.to_grid(((eta_new - em_n) / es_n)[:, None].float()) * c.mask
        return torch.cat([columns_z, sst_z, sss_z, uv_z, eta_z.to(stepped.dtype)], 1), frazil, moved


ICE_LAYER = 100.0     # m: the water the ice's friction acts on; 20 m took a tenth off day-1 current skill (the network has learned part of this friction), 100 m nothing, and stops the same blow-ups (2026-12-22)
SMOOTH_ETA = 0.05     # m/s: MOM's vel_micom_lap (ocean_barotropic_nml)
U_RESIDUAL = 0.05     # m/s: MOM's uresidual (ocean_bbc_nml), the unresolved tides' and waves' speed at the floor
SST_ABOVE, SSS_ABOVE = 30.0, 10.0   # v11d: the surface's envelope above its column's mean (C, psu)
ETA_MAX, OUT_MAX = 10.0, 1000.0     # v11b: sea level's absolute limit (m); the network's raw output's (typical steps' changes)
RHO_ICE, L_FRESH, HFRAZILMIN = 917.0, 3.34e5, 0.05      # CICE: rhoi, Lfresh (J/kg), hfrazilmin (m)
CP_CICE, CHIO, USTAR_MIN = 3989.0, 0.006, 5e-4      # CICE's frzmlt_bottom_lateral (its output fits 0.006, not cice_in.nml's chio 0.004)
RHO_W, DRAGIO = 1026.0, 0.00536     # CICE: rhow, dragio (cice_in.nml)
RHO_SNOW = 330.0        # CICE rhos (kg/m3)
AREA_GROWS, AREA_ZAP = 1e-3, 1e-5     # ice fraction: above it the ice grows; below it what is left melts (_ice)
LF_SNOW, CP0_MOM = 3.337e5, 3992.10322329649
RHO0_MOM, DZT0_MOM = 1035.0, 2.3035     # MOM's rho0 (kg/m3) and its top cell's thickness at rest (m; exact/meltpot_eta.py)
NANCHK, NANCHK_LEFT = os.environ.get("NANCHK") == "1", [5]      # names the first non-finite outputs
FHOCN_SLACK = 5.0          # W/m2: fhocn_ai's lower bound below the melt potential (see FastJoint._core)
# CICE's category bounds (iceh NCAT, kcatbound=0) and its rebin (ice_itd.F90): a category whose mean thickness is
# above its upper bound moves whole into the next, upward from category 1; then one whose thickness is at or below the
# lower bound moves whole into the one below, downward (exact/categories.py)
HIN_MAX = (0.6445072, 1.391433, 2.470179, 4.567288)


# the networks' channels: those at the cells' corners (U-points), and those that change sign across the fold
N_GEO = 3                                                          # v20 full: log depth, Coriolis, log cell area
OCEAN_IN, OCEAN_OUT = 2 * 6 + 5 + 2 + N_GEO + T.NOISE_CHANNELS, 11       # two states, the fluxes, eta's two, noise; + faces; eta's east, north faces (v11b)
OCEAN_CORNER = (4, 5, 10, 11, 14, 15)                            # u, v of both states, the stress (on MOM's corners)
OCEAN_VECTOR = OCEAN_CORNER
OCEAN_CORNER_OUT = (4, 5)
ICE_IN = icep.N_IN - 2 + N_GEO + T.NOISE_CHANNELS                  # v20a: - sin, cos day of year + geography
ICE_CORNER = (icep.U, icep.VV, icep.N_STATE + icep.U, icep.N_STATE + icep.VV,
              2 * icep.N_STATE + icep.N_ATM + 2, 2 * icep.N_STATE + icep.N_ATM + 3)     # ice and ocean u, v (wind, slope: centres)
ICE_VECTOR = tuple(icep.VECTOR_INPUTS)
ICE_CORNER_OUT = (61, 62)


def networks(shape):
    """-> the ocean's and the ice's network"""
    return (unet.ForwardUNet(OCEAN_IN, OCEAN_OUT, shape, OCEAN_CORNER, OCEAN_VECTOR, OCEAN_CORNER_OUT),
            unet.ForwardUNet(ICE_IN, icep.OUTPUTS, shape, ICE_CORNER, ICE_VECTOR, ICE_CORNER_OUT))


def load_partial(module, sd):
    """v20a (2026-12-24): old weights into a network with more (or fewer) input channels, for the compiled-step checks:
    each tensor copied where the shapes overlap, the rest left as built"""
    own = module.state_dict()
    with torch.no_grad():
        for k, v in sd.items():
            if k in own:
                if own[k].shape == v.shape:
                    own[k].copy_(v)
                elif own[k].dim() == v.dim():
                    sl = tuple(slice(0, min(a, b)) for a, b in zip(own[k].shape, v.shape))
                    own[k][sl].copy_(v[sl])


SMOKE_H = None         # smoke_v20b.py: a list collects each step's mixed-layer depth (eager runs only)
H_MIX0 = 30.0          # m, v20 full: the mixed layer at the network's output 0 (a typical depth; a design choice, not a fit)
TRANSPORT_GAIN = float(os.environ.get("TRANSPORT_GAIN", "1.0"))   # v20 full: the columns' transport scale x this (see _ocean)
RESTORING = float(os.environ.get("RESTORING", "1"))               # v20 full: MOM's SSS restoring (OMIP forcing); 0 for scenarios
CLIM, ETA_FIXED = None, None       # v20a: set by FastJoint: ACCESS-OM2's climatology (Normalisation, EtaNorm), the fixed eta scales
DEPTH_CLASSES = (200.0, 1000.0)    # v20a: shelf < 200 m, slope 200-1000 m, deep > 1000 m


def fix_tables(mean, var, ht, area, extensive=()):
    """v20a (2026-12-24): a per-cell, per-day normalisation (basis coefficients mean, var (NB, C, N)) -> one mean and
    variance per variable and depth class, constant in time: (C, N) each, for the basis's constant term. The class's
    area-weighted mean, and its variance about it: each cell's own variance plus its mean's seasonal and diurnal
    variance (the harmonics' mean squares) plus its time-mean's departure from the class's. Extensive channels (the
    columns' heat and salt content) are taken per metre of depth and scaled back by each cell's depth: content scales
    with depth, which is geometry, not climatology."""
    NB = mean.shape[0]
    ms = torch.zeros(NB, dtype=torch.float64, device=mean.device)
    ms[1:7] = 0.5                                       # annual harmonics: cos, sin
    for k0 in (7, 13):                                  # diurnal k = 1, 2: modulation 1 (0.5), cos year, sin year (0.25)
        ms[k0:k0 + 2], ms[k0 + 2:k0 + 6] = 0.5, 0.25
    per = torch.ones(mean.shape[1], ht.shape[0], dtype=torch.float64, device=mean.device)
    for ch in extensive:
        per[ch] = ht.double().clamp_min(1.0)
    m0 = mean[0].double() / per
    seas = (mean.double() ** 2 * ms[:, None, None]).sum(0) / per ** 2
    v0 = var[0].double().clamp_min(0) / per ** 2
    cls = torch.bucketize(ht.double(), torch.tensor(DEPTH_CLASSES, dtype=torch.float64, device=ht.device))   # 0, 1, 2
    out_m, out_v = torch.zeros_like(m0), torch.zeros_like(m0)
    for k in range(len(DEPTH_CLASSES) + 1):
        w = (area * (cls == k)).double(); w = w / w.sum()
        mu = (m0 * w).sum(-1, keepdim=True)
        vk = ((v0 + seas + (m0 - mu) ** 2) * w).sum(-1, keepdim=True)
        sel = (cls == k)[None].expand_as(m0)
        out_m = torch.where(sel, mu.expand_as(m0), out_m)
        out_v = torch.where(sel, vk.expand_as(m0), out_v)
    return out_m * per, out_v * per ** 2


class EtaNorm(nn.Module):
    """eta's mean and std at global steps, as native.Normalisation's (the same basis, floor)"""
    def __init__(self, device):
        super().__init__()
        e = torch.load(nat.NATIVE_CACHE / "ugrid" / "normalisation_eta.pt", weights_only=False)
        self.register_buffer("m", e["state_mean"][:, 0].double().to(device), persistent=False)        # (NB, N)
        self.register_buffer("v", e["state_var"][:, 0].double().to(device), persistent=False)
        self.register_buffer("floor", e["state_std_floor"][0].double().to(device), persistent=False)  # (N,)
        self.tend = float(e["tendency_std"][0])

    def stats(self, steps):
        b = nat.basis(steps).to(self.m.device).double()                                              # (B, NB)
        return b @ self.m, torch.maximum((b @ self.v).clamp(min=0).sqrt(), self.floor)


BASAL_MELT = os.environ.get("BASAL_MELT", "1") == "1"   # v19b: ocean heat to the ice melts it (energy kept)
ICE_GEOM = os.environ.get("ICE_GEOM", "1") == "1"   # v19d: ridging (4 Hstar) and grounding limits on piling ice
H_STAR = 25.0                                        # m, CICE ridging Hstar (Lipscomb et al. 2007)
SNOW_BOUND = os.environ.get("SNOW_BOUND", "1") == "1"   # v19f: snow only from snowfall; snow-ice uses its snow
VIRTUAL_SALT = os.environ.get("VIRTUAL_SALT", "1") == "1"   # v19f: the ice's fresh water dilutes the column (virtual salt)
ICE_PRESSURE = os.environ.get("ICE_PRESSURE", "1") == "1"   # v19g: ice moves up its strength gradient only as far as the wind can push
P_STAR, C_STRENGTH = 2.75e4, 20.0                          # CICE ice strength (Hibler 1979)
RHO_AIR, CD_AIR = 1.3, 1.2e-3                               # air density, ice-air drag (CICE-type constants)
SST_SOURCE = os.environ.get("SST_SOURCE", "1") == "1"   # v19h: the network cannot warm SST past its sources
LEAD_GROWTH = os.environ.get("LEAD_GROWTH", "0") == "1"   # v20c (2026-12-25): off: with the full fluxes, open-water freezing is frazil over h already; v19i's lead term (a stand-in for the climatological loss v19's floor dropped) double-counted it, ~0.3 m/day of room at -30 C air, and v20b epoch 2 grew 40-100 m ice by basal growth (Spartan) #   # v19i: growth in the open fraction joins the growth bound
MELT_LIMIT = os.environ.get("MELT_LIMIT", "0") == "1"   # v20f: CICE's -200 W/m2 meltlimit (off)
ENTRAIN_DEEPEN = os.environ.get("ENTRAIN_DEEPEN", "1") == "1"   # v20n test: entrainment on deepening (free runs, B = 1)
AREA_MELT_VOL = os.environ.get("AREA_MELT_VOL", "1") == "1"     # v20n test: area melt takes its volume
MOUTH_RESET = os.environ.get("MOUTH_RESET", "0") == "1"     # v20d river-mouth h = ht and SST/SSS := column (v20m: off)
SHALLOW_RESET = os.environ.get("SHALLOW_RESET", "0") == "1" # v20e h >= ht: SST/SSS := column
COURANT_CAP = os.environ.get("COURANT_CAP", "1") == "1"     # v20d Courant cap on rule 1
ETA_LOCAL_FW = os.environ.get("ETA_LOCAL_FW", "0") == "1"   # v20k: local freshwater on eta (off)
SURF_FW_MEAN0 = os.environ.get("SURF_FW_MEAN0", "1") == "1"   # v20j: surface dilution by the water less its global mean
ICE_BOUND_MODE = os.environ.get("ICE_BOUND_MODE", "slab")   # v20i: total (v18b) | slab | adjacent
WARM_NO_GROWTH = os.environ.get("WARM_NO_GROWTH", "1") == "1"   # v20h: no ice growth/new area on water >= 0.5 K above freezing
LAYER_IN_COLUMN = os.environ.get("LAYER_IN_COLUMN", "1") == "1"   # v20h: SST/SSS bounded by what the column can hold
STIR = os.environ.get("STIR", "0") == "1"               # v20c: the wind-stirring floor on h; v20g: off (the hot 2.3 m layers it was for were the missing virtual heat; with it on, ep7 weights drifted column T -0.59 vs -0.13 C/decade, Spartan)
ENTRAIN = os.environ.get("ENTRAIN", "0") == "1"   # v20d: off: with the column mean as the water below it entrained abyssal water into the tropical surface (SST -0.9 C, column +0.39 C/decade on v20b ep2 weights, Spartan) #   # v20c: wind entrainment into a light surface layer
KT_M = 0.5                                        # Kraus-Turner wind-mixing efficiency m (Davis et al. 1981)
S_PULL = os.environ.get("S_PULL", "0") == "1"       # v19: the SSS pull to ACCESS climatology (v18f and before: on)
ENVELOPE = os.environ.get("ENVELOPE", "0") == "1"   # v19: SST/SSS envelope above the column (v18f and before: on)
H_ZAP = float(os.environ.get("H_ZAP", "0.01"))   # v18f: m; a category thinner than this goes to the ocean as melt
CONV_RATE = float(os.environ.get("CONV_RATE", "0.5"))   # v18e: per day per psu of density excess
CONV_REF = os.environ.get("CONV_REF", "column")          # v18e: instability against the column mean (column) or the usual state (usual)
CONV_DEADZONE = float(os.environ.get("CONV_DEADZONE", "1.0"))   # psu of excess ignored: 1.0 acts in 0.4-1.0% of ACCESS 1985 cells (Spartan diag/conv_truth_column.log)  # v20m: 1.0 (guard for gross instability only: relaxing to the column mean cut ACCESS-OM2 Jul-Oct, Spartan round 2)
ICE_GROW_HEADROOM = float(os.environ.get("ICE_GROW_HEADROOM", "1.0"))   # v18b: x the conduction bound, on the cell total
ICE_GROW_BOUND = os.environ.get("ICE_GROW_BOUND", "1") == "1"   # v18: conduction bound on basal growth
ICE_STRENGTH = os.environ.get("ICE_STRENGTH", "0") == "1"       # v18: no net ice-volume inflow beyond ICE_H_MAX
ICE_H_MAX = float(os.environ.get("ICE_H_MAX", "15.0"))           # m of ice per unit cell area
CANCEL = float(os.environ.get("CANCEL", "0.25"))           # the share of the budget's melt the network may cancel at most
NET_TOTAL = os.environ.get("NET_TOTAL", "0") == "1"       # weights from before v15


def rebin(ext):
    """ext (B, 15, N): areas, ice volumes, snow volumes of the 5 categories -> each within CICE's bounds"""
    a, v, sn = [list(ext[:, k * 5:(k + 1) * 5].unbind(1)) for k in range(3)]
    def move(src, dst, cond):
        for x in (a, v, sn):
            x[dst] = torch.where(cond, x[dst] + x[src], x[dst]); x[src] = torch.where(cond, torch.zeros_like(x[src]), x[src])
    for n in range(4):
        move(n, n + 1, (a[n] > 1e-10) & (v[n] > HIN_MAX[n] * a[n]))
    for n in range(3, -1, -1):
        move(n + 1, n, (a[n + 1] > 1e-10) & (v[n + 1] <= HIN_MAX[n] * a[n + 1]))
    return torch.cat([torch.stack(a, 1), torch.stack(v, 1), torch.stack(sn, 1)], 1)


def ice_fields(state):
    """the ice state's spectral-loss fields (B, 5, N): total concentration, ice and snow volume, u, v"""
    return torch.stack([state[:, icep.A].sum(1), state[:, icep.V].sum(1), state[:, icep.S].sum(1),
                        state[:, icep.U], state[:, icep.VV]], 1)


def spectral_loss_j(H, W, corner, per_decade):
    """the spectral loss along the grid's columns, as om2_loss_functions.spectral_loss along its rows (the mean squared
    difference of log10 energy by wavenumber band), which row-to-row stripes are invisible to. A column carries on over
    the tripole fold down its mirror column, so it is a closed line from land to land; wavenumbers in cells.
    corner: the variables at corners (their mirror, and their sign across the fold)"""
    n = 2 * H
    k = torch.arange(1, n // 2 + 1, dtype=torch.float64) / n
    band = torch.floor((torch.log10(k) - torch.log10(k[0])) * per_decade).long()
    band = torch.unique(band, return_inverse=True)[1]

    def loss(pred, target, mask):
        x = torch.stack([pred.float(), target.float()]) * mask.to(pred.device, torch.float32)             # (2, B, P, H, W)
        far_t = x.flip(-2).flip(-1)
        far_u = -torch.cat([torch.roll(x[..., :-1, :].flip(-2).flip(-1), -1, -1), torch.zeros_like(x[..., :1, :])], -2)
        is_u = torch.zeros(x.shape[2], dtype=torch.bool, device=x.device); is_u[list(corner)] = True
        line = torch.cat([x, torch.where(is_u[None, None, :, None, None], far_u, far_t)], -2)[..., : W // 2]
        power = torch.fft.rfft(line.transpose(-1, -2), dim=-1).abs().square()[..., 1:].sum(-2) / n ** 2 / W
        energy = power.new_zeros(*power.shape[:-1], int(band.max()) + 1).index_add(-1, band.to(x.device), power)
        floor = 1.0e-8 * energy[1].sum(-1, keepdim=True) + 1.0e-20
        return (torch.log10(energy[0] + floor) - torch.log10(energy[1] + floor)).square().mean()
    return loss


class WaveletLoss:
    """the spectral loss that knows where (test D, 2026-12-17): the mean squared difference of log10 energy between prediction
    and truth by scale, direction and place. Along i and along j each field is split into LEVELS scales (2-4, 4-8, .. 64-128
    cells) by differences of successive smoothings (1-2-1, spaced 2^l cells, over the ocean cells only, so that a coast is no
    fine-scale energy); a scale's energy is averaged over windows of ~4 of its wavelengths, half overlapping (so none of
    the ocean lies at an edge of all its windows). Columns go on across the tripole fold.
    corner: the variables at corners (their mirror, sign and mask: mask_u). Every window, scale, variable counts alike."""
    LEVELS, GHOST, MIN_WET = 6, 128, 0.25

    def __init__(self, mask, mask_u, corner, n_vars):
        is_u = torch.zeros(n_vars, dtype=torch.bool); is_u[list(corner)] = True
        self.is_u = is_u
        m = torch.where(is_u[:, None, None], mask_u.cpu().float()[None], mask.cpu().float()[None])       # (P, H, W)
        self.m = self.extend(m[None], sign=1.0)                                                            # (1, P, H', W)
        self.H = mask.shape[0]
        self.norm = {}                          # the smoothed mask at each level, direction
        for d in (-1, -2):
            for l in range(self.LEVELS):
                self.norm[d, l] = self.blur(self.m, d, l).clamp_min(1e-6)
        self.wet = [self.pool(self.m, l) for l in range(self.LEVELS)]

    def extend(self, x, sign=-1.0):
        """(.., P, H, W) -> (.., P, H + GHOST, W): the rows beyond the fold"""
        g = self.GHOST; f = x.flip(-2).flip(-1)
        far_t = f[..., :g, :]                                                        # row H-1-g, column W-1-i
        far_u = sign * torch.roll(f, -1, -1)[..., 1:g + 1, :]                       # row H-2-g, column W-2-i
        return torch.cat([x, torch.where(self.is_u.to(x.device)[:, None, None], far_u, far_t)], -2)

    @staticmethod
    def blur(x, d, l):
        s = 2 ** l
        if d == -1:
            return 0.5 * x + 0.25 * (torch.roll(x, s, -1) + torch.roll(x, -s, -1))
        z = torch.zeros_like(x[..., :s, :])
        return 0.5 * x + 0.25 * (torch.cat([z, x[..., :-s, :]], -2) + torch.cat([x[..., s:, :], z], -2))

    def pool(self, e, l):
        """means over square windows of 16 x 2^l cells (at most 120 rows or columns), half overlapping, periodic along i"""
        k = min(16 * 2 ** l, 120); h = k // 2
        lead = e.shape[:-2]; e = e.reshape(-1, 1, *e.shape[-2:])
        e = torch.cat([e, e[..., :k]], -1)
        e = F.avg_pool2d(e, (k, k), stride=(h, h))
        rows = self.H // h if hasattr(self, "H") else e.shape[-2]
        e = e[..., :max(rows, 1), :-(-360 // h)]
        return e.reshape(*lead, *e.shape[-2:])

    def __call__(self, pred, target, mask=None, parts=False):
        dev = pred.device
        if self.m.device != dev:
            self.m = self.m.to(dev); self.norm = {k: v.to(dev) for k, v in self.norm.items()}; self.wet = [w.to(dev) for w in self.wet]
        x = self.extend(torch.stack([pred.float(), target.float()])) * self.m                             # (2, B, P, H', W)
        out = []
        for d in (-1, -2):
            a = x
            for l in range(self.LEVELS):
                b = self.blur(a, d, l) / self.norm[d, l] * self.m
                e = self.pool((a - b).square(), l) / self.wet[l].clamp_min(1e-6)                           # (2, B, P, h, w)
                ok = (self.wet[l] >= self.MIN_WET).float()
                level = (e[1] * ok).sum((-1, -2), keepdim=True) / ok.sum((-1, -2), keepdim=True)           # ACCESS's mean energy
                floor = 1.0e-3 * level + 1.0e-20                                                           # below it: not scored
                q = (torch.log10(e[0] + floor) - torch.log10(e[1] + floor)).square()
                out.append((q * ok).sum((-1, -2)) / ok.sum((-1, -2)))                                      # (B, P)
                a = b
        out = torch.stack(out)                                                                             # (2 LEVELS, B, P)
        return out if parts else out.mean()


WATCH_DAYS = (0, 9, 39)
WATCH_REGIONS = ("all", "Arctic", "N Atlantic")


def watch_sums(day_z, truth, mask, area, steps3):
    """validation's own checks of a day (2 members): sums to add over the GPUs, (regions, 8, variables):
    energy of the 2-3 cell part along i (emulator, ACCESS), along j (the same two), variance beyond 64 cells along i (the
    same two); |member - member|, |member - ACCESS| (area-weighted); and (2, variables): step-to-step flip, field energy"""
    m = mask.to(day_z.device).bool(); H, W = m.shape
    J, I = torch.meshgrid(torch.arange(H, device=m.device), torch.arange(W, device=m.device), indexing="ij")
    regions = (m, m & (J >= 260), m & (J >= 205) & (J < 260) & (I >= 230) & (I < 272))
    out = torch.zeros(3, 8, day_z.shape[1], device=m.device, dtype=torch.float64)
    for c, ax in ((0, -1), (2, -2)):
        ok = m & torch.roll(m, 1, ax) & torch.roll(m, -1, ax)
        if ax == -2:
            ok[0] = False; ok[-1] = False
        for e, f in enumerate((day_z, truth)):
            r = (f - 0.25 * (torch.roll(f, 1, ax) + 2 * f + torch.roll(f, -1, ax))).double().square().mean(0)
            for g, reg in enumerate(regions):
                out[g, c + e] = (r * (ok & reg)).sum((-1, -2))
    for e, f in enumerate((day_z, truth)):
        p = torch.fft.rfft((f * m).double(), dim=-1).abs().square()[..., 1:6].sum((-1, -2)).mean(0)   # wavelengths of 72+ cells
        out[0, 4 + e] = p
    w = area.to(m.device).double() * m
    out[0, 6] = ((day_z[0] - day_z[1]).abs().double() * w).sum((-1, -2)); out[0, 7] = ((day_z - truth).abs().mean(0).double() * w).sum((-1, -2))
    a, b, c = (s.double() * m for s in steps3)
    flip = torch.stack([((a - 2 * b + c) / 4).square().sum((0, -1, -2)), b.square().sum((0, -1, -2))])
    return out, flip


class LargeErrorLoss:
    """the third loss (2026-12-18): an error larger than all of the cell's own spread in ACCESS-OM2, 1970-2003 (the largest
    less the smallest departure from its seasonal normal: ranges.py), is no weather but a failure. CRPS pulls on it no harder
    than on an ordinary error; this grows with the square of the excess (linearly beyond KNEE, so one runaway cell
    cannot take a whole update), and is 0 for every other cell. It is the error against the same day's truth, not the
    distance from a climatology: an unusual state that is right costs nothing. Every cell counts the same (no area
    weight: the failures start in small Arctic cells); the mean over the cells and variables that are out (at least 50)."""
    KNEE = 10.0
    FLOOR = 50.0

    def __init__(self, spread, mask):
        # the tolerance: k x the cell's own std in ACCESS-OM2 (cell_std.py; until 2026-12-18 its range, at least 1 unit:
        # Torres Strait's currents, near still in ACCESS-OM2, were let 0.51 m/s off); 0.01 only against dividing by nothing
        self.limit, self.n = spread.clamp_min(0.01)[None], float(mask.sum()) * spread.shape[0]      # (1, 7, H, W)

    def excess(self, pred, target):
        return torch.relu((pred.float() - target.float()).abs() - self.limit)

    def __call__(self, pred, target):
        # the mean over the cells (and variables) that are out, not over all of them (2026-12-18): over all ~70,000 cells
        # 4 failing cells each got 1/70,000 of the weight (Torres Strait sat 3 ranges out for 11 epochs, at a sixth of the
        # push). At least FLOOR per sample, so one cell alone cannot take the whole weight
        x = self.excess(pred, target)
        out = float((x > 0).sum())
        return torch.where(x < self.KNEE, x.square(), 2 * self.KNEE * x - self.KNEE ** 2).sum() / max(out, self.FLOOR * pred.shape[0])



# v16 (2026-12-22): the out-of-range windows (full.OOR_SHARE of updates): 5 days from ACCESS-OM2's state with smooth
# surface patches far outside its range; fast.window's loss asks each day's excess beyond OOR_C to shrink at least at
# ACCESS-OM2's rate. 5 days of v15 showed it plainly (joint_v15_diag/vtest.py): +3 psu patches grew ~1%/day in 3 of 4
OOR_VARS = (2, 3)                                                  # SST, SSS (state channels)
OOR_C = float(os.environ.get("OOR_C", "3"))                        # typical departures (z) not counted
OOR_RATE = torch.tensor([0.03, 0.012], dtype=torch.float64)       # 1/day: ACCESS-OM2's deep-ocean decay, SST, SSS
OOR_WEIGHT = float(os.environ.get("OOR_WEIGHT", "10"))
OOR_DAYS = 5
OOR_LOG = []                                                       # each out-of-range day's term (full.py reports)


def oor_patches(lat, lon, mask_grid, to_grid, n_batch, gen, device):
    """(B, 2, H, W) z: per sample 1-4 Gaussian patches (radius 400-1500 km) of 4-15 typical departures, each of random
    sign, on SST only, SSS only or both (independent signs); centres at random ocean cells (lat, lon: (N,) degrees)"""
    N = lat.shape[0]; out = torch.zeros(n_batch, 2, N, dtype=torch.float64)
    p1 = torch.deg2rad(lat.double())
    for b in range(n_batch):
        for _ in range(int(torch.randint(1, 5, (1,), generator=gen))):
            j = int(torch.randint(N, (1,), generator=gen)); r = 400e3 + 1100e3 * float(torch.rand(1, generator=gen))
            dl = torch.deg2rad(lon.double() - float(lon[j]))
            dist = 6.371e6 * torch.arccos((torch.sin(p1) * torch.sin(p1[j]) + torch.cos(p1) * torch.cos(p1[j]) * torch.cos(dl)).clamp(-1, 1))
            shape = torch.exp(-0.5 * (dist / r) ** 2); which = int(torch.randint(3, (1,), generator=gen))
            for v in range(2):
                if which == 2 or which == v:
                    amp = (4 + 11 * float(torch.rand(1, generator=gen))) * (1 if float(torch.rand(1, generator=gen)) < 0.5 else -1)
                    out[b, v] += amp * shape
    return to_grid(out.float().to(device)) * mask_grid

def window(joint, data, loader, days, n_days, grad_days, losses, mask, area, device, n_members=1, backward=None, watch=None, parts_out=None,
           start=None, pool=False, cells_out=None, day_weight=None, oor=None):
    """rollouts of n_days days from ACCESS-OM2's state at the start of each of `days`; the daily means against the
    truth's. On the gradient days (grad_days) the graph is the day's own (it starts from a detached state) and its
    backward runs at its end (backward(loss)). losses (field, spectral): field the fair CRPS of the members, spectral
    (weight, along i, along j), on the ocean's 7 variables and the ice's 5 of ice_fields.
    -> the gradient days' mean loss (detached), every day's (ocean, ice) loss (n_days, 2)"""
    c = joint.step.coupler
    S = nat.STEPS_PER_DAY
    field, (w_ocean, wave_ocean, w_ice, wave_ice, spec_i, spec_j, w_large, large) = losses      # spec_*: v5's global loss (reported only)
    def spectral(pred, target, corner):
        return w_ocean * wave_ocean(pred, target) if corner == "ocean" else w_ice * wave_ice(pred, target)
    def old_spectral(pred, target, corner):
        return 0.5 * (spec_i(pred_t=pred, target_t=target, mask=mask) + spec_j[corner](pred, target, mask))
    if start is None:
        last2 = data.true_start(days, c.to_grid).last2
        last2_ice, frazil, parts = data.ice_start(days, device)
        eta2 = data.eta_start(days, c.to_grid)                                       # (B, 2, H, W) z
    else:       # the drifted pool's states (full.pool_main), each repeated for the members
        last2, eta2, frazil, parts = (start[k] for k in ("last2", "eta2", "frazil", "parts"))
        last2_ice = torch.cat([start["ice_prev"], start["ice_cur"]], 1)
    joint.fast = data.fast_start(days, device, start.get("fast") if start else None)
    ice_prev, ice_cur = last2_ice[:, :18], last2_ice[:, 18:]
    if oor is not None:     # v16: the out-of-range windows: ACCESS-OM2's state + smooth surface patches (oor_patches)
        # v20a (2026-12-24): the patches are in ACCESS-OM2's per-cell z (OOR_C and the loss's e_now are); the start's z
        # is in the fixed scales, so each patch is put in those: x std_clim / std_fixed at the start's step
        st_ = torch.as_tensor(days, device=last2.device) * S - 1
        r_ = c.to_grid((joint.clim.state(st_)[1][:, list(OOR_VARS)] / c.normalisation.state(st_)[1][:, list(OOR_VARS)]).float())
        oor_n = oor * r_
        last2 = last2.clone(); last2[:, list(OOR_VARS)] += oor_n.to(last2.dtype); last2[:, [6 + v for v in OOR_VARS]] += oor_n.to(last2.dtype)
        aw_ = (area / area.sum()).float()                 # (H, W), 0 on land
        # the start's own excess: the patches are departures from ACCESS-OM2's state, in its typical departures (z)
        # v16b (2026-12-22): the excess counted over each patch's own cells only (|patch| > OOR_C at the start); v16 summed
        # it over the whole ocean, so a patch just over the threshold set a tiny start and ordinary forecast errors
        # elsewhere made the ratio 10-500 (update losses 14-54, one non-finite)
        m_ = (oor.abs() > OOR_C).float()                    # (B, 2, H, W)
        e_prev = torch.stack([(torch.relu(oor[:, i].abs() - OOR_C) * aw_ * m_[:, i]).flatten(1).sum(1) for i in range(len(OOR_VARS))], 1).float()
        has_ = (e_prev > 1e-9).float()                     # (B, 2): a tracer without a patch counts nothing
    area_w = (joint.ice.area / joint.ice.area.sum()).float()[None, None]
    grad_loss, every, carry = 0.0, [], None
    loader.request(days)
    for day in range(n_days):
        day_inputs = loader.get()
        if day + 1 < n_days:
            loader.request(days + day + 1)
        with_grad = day in grad_days and torch.is_grad_enabled()
        if with_grad:
            last2, eta2, ice_prev, ice_cur, frazil, parts = (x.detach() for x in (last2, eta2, ice_prev, ice_cur, frazil, parts))
            joint.fast = tuple(x.detach() for x in joint.fast)
        day_sum, st_sum, fl_sum, sp_sum, eta_sum = 0.0, 0.0, 0.0, 0.0, 0.0
        with torch.set_grad_enabled(with_grad):
            for k in range(S):
                inputs = T.npl.step_inputs(day_inputs, k)
                with torch.autocast("cuda", dtype=torch.float16):
                    pred, ice_new, ice_flux, split, frazil = joint(last2, eta2, ice_prev, ice_cur, parts, frazil, inputs, carry)
                carry = joint.carry
                if watch is not None and day in WATCH_DAYS and k >= S - 3:
                    steps3 = (steps3 if k > S - 3 else []) + [pred[:, :6].float()]
                pred, eta_new = pred[:, :6].float(), pred[:, 6:7].float()
                last2 = torch.cat([last2[:, 6:], pred.to(last2.dtype)], 1)
                eta2 = torch.cat([eta2[:, 1:], eta_new.to(eta2.dtype)], 1)
                em, es = joint.eta_norm.stats(inputs["steps"])
                eta_sum = eta_sum + c.at_ocean(eta_new)[:, 0].double() * es + em
                day_sum = day_sum + c.physical(c.at_ocean(pred).double(), inputs["steps"])
                st_sum, fl_sum, sp_sum = st_sum + ice_new, fl_sum + ice_flux, sp_sum + split
                ice_prev, ice_cur, parts = ice_cur, ice_new, ice_flux
            # v20a (2026-12-24): the loss in ACCESS-OM2's per-cell scales (joint.clim), as v19i's: the same weighting of
            # quiet and noisy regions; the networks' own scales are fixed
            mean, std = joint.clim.state(inputs["steps"] - S // 2)
            em, es = joint.clim_eta.stats(inputs["steps"] - S // 2)
            day_z = c.to_grid(torch.cat([(day_sum / S - mean) / std, ((eta_sum / S - em) / es)[:, None]], 1).float())
            truth = c.to_grid(torch.cat([data.day_z(days + day), data.eta_day_z(days + day)[:, None]], 1))
            crps_o = field(pred_t=day_z, target_t=truth, mask=mask, area=area, n_members=n_members)
            spec_o = spectral(day_z, truth, "ocean")
            large_o = large(day_z, truth)
            # from the drifted pool: no CRPS (its weather is not ACCESS-OM2's that day, and CRPS would pull it there,
            # as the old pool's did, 2026-12-10), only what no weather excuses (the large-error loss) and the spectra
            ocean_loss = (spec_o + w_large * large_o) if pool else (crps_o + spec_o + w_large * large_o)
            if oor is not None:
                # v16 (2026-12-22): beyond OOR_C typical departures from ACCESS-OM2's own day (the unperturbed truth),
                # each surface tracer's excess must shrink day by day at least at ACCESS-OM2's rate (OOR_RATE: its
                # slowest, deep-ocean decay of surface-column departures, joint_colmix/decay.py); one-sided, nothing
                # within the range, no pull to the truth itself. By induction a run whose every day does so stays bounded
                e_now = torch.stack([(torch.relu((day_z[:, v] - truth[:, v]).abs() - OOR_C) * aw_ * m_[:, i]).flatten(1).sum(1) for i, v in enumerate(OOR_VARS)], 1).float()   # (B, 2)
                # the day's growth beyond ACCESS-OM2's rate, as a share of the day before's excess, at most 1 (doubling)
                oor_term = ((torch.relu(e_now - e_prev * torch.exp(-OOR_RATE.to(e_now))) / e_prev.clamp_min(1e-9)).clamp(max=1.0) * has_).sum(1).mean()
                ocean_loss = ocean_loss + OOR_WEIGHT * oor_term
                e_prev = e_now.detach()
                OOR_LOG.append(float(oor_term.detach()))
            if watch is not None and day in WATCH_DAYS:
                watch[day] = watch_sums(day_z[:, :6], truth[:, :6], mask, area, steps3)
            truth_ice = day_inputs["ice_truth"].clone()
            truth_ice[:, 24:28] /= S
            st_mean = st_sum / S
            ice_loss = T.ice_day_loss(joint.ice, st_mean, fl_sum / S, sp_sum / S, truth_ice, area_w, n_members)[0]
            crps_i = ice_loss
            ice_z, ice_t = c.to_grid(ice_fields(st_mean).float()), c.to_grid(ice_fields(truth_ice[:, :18]).float())
            spec_i_ = spectral(ice_z, ice_t, "ice")
            ice_loss = spec_i_ if pool else crps_i + spec_i_
            if parts_out is not None:       # validation: each term by itself, and v5's global spectral loss (weight 1)
                parts_out.append(torch.stack([x.detach().float() for x in (crps_o, spec_o, (old_spectral(day_z, truth, "ocean") if not with_grad else crps_o.new_zeros(())),
                                                                          crps_i, spec_i_, (old_spectral(ice_z, ice_t, "ice") if not with_grad else crps_o.new_zeros(())),
                                                                          large_o, (large.excess(day_z, truth) > 0).float().sum() / len(day_z))]))
        if cells_out is not None:       # the day's 5 cells furthest beyond their range: (excess in ranges, variable x cell index)
            e_ = large.excess(day_z.detach(), truth).nan_to_num(0.0)
            r_ = (e_ / large.limit).flatten(1).amax(0); top_ = r_.topk(5)
            cells_out.append((top_.values, top_.indices, e_.flatten(1).amax(0)[top_.indices]))      # + the excess in z there
        every.append(torch.stack([ocean_loss.detach(), ice_loss.detach()]))
        if with_grad:
            day_loss = (ocean_loss + T.ICE_WEIGHT * ice_loss) / len(grad_days)
            if day_weight is not None:      # v11g: the day's loss over its lead time's typical loss (full.DAY_SCALE)
                day_loss = day_loss * day_weight[day]
            if not torch.isfinite(day_loss):        # this rollout has run away: its days so far have taught, the rest cannot
                every += [torch.full_like(every[-1], float("nan"))] * (n_days - day - 1)
                break
            if backward is not None:
                backward(day_loss)
            grad_loss = grad_loss + day_loss.detach()
            last2, eta2, ice_prev, ice_cur, frazil, parts = (x.detach() for x in (last2, eta2, ice_prev, ice_cur, frazil, parts))
            joint.fast = tuple(x.detach() for x in joint.fast)
    return grad_loss, torch.stack(every)
