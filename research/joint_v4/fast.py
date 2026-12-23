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
from pathlib import Path

import math
import os
import torch
import torch.nn as nn
import torch.distributed as dist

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


VELOCITY_FACTOR, VELOCITY_FLOOR = 3.0, 0.1     # m/s floor


class FastJoint(nn.Module):
    def __init__(self, joint):
        super().__init__()
        self.inner = joint
        self.step, self.ice = joint.step, joint.ice
        idx, weight = ell(joint.stress_ops)            # (same_index, to_ugrid): odd, even global MOM steps
        device = joint.year_starts.device
        self.register_buffer("stress_idx", idx.to(device), persistent=False)
        self.register_buffer("stress_w", weight.float().to(device), persistent=False)
        # VEL_PROJECT=1 (diagnostic, 2026-12-16): the surface velocities projected onto MOM's B-grid range each step
        # (bgrid.project): removes the tracer-cell checkerboard, which corner (U) velocities cannot have
        self.vel_project = os.environ.get("VEL_PROJECT") == "1"
        if self.vel_project:
            import bgrid
            op = bgrid.build(None, None)
            self.bgrid_op = tuple(op[k].to(device) for k in ("t_idx", "t_w", "u_idx", "u_w"))
        # the surface velocity bound: |u|, |v| at most VELOCITY_FACTOR x ACCESS-OM2's largest at the cell (1.5 h,
        # 1970-1980; vbound/velocity_stats.py), at least VELOCITY_FLOOR: a guard against runaway currents, as the SST
        # and SSS bounds are (never reached near ACCESS-OM2's states)
        stats = Path(__file__).parent / "vbound" / ("velocity_stats_u.pt" if UGRID else "velocity_stats.pt")
        vmax = (torch.load(stats, weights_only=False)["max_abs"].double() * VELOCITY_FACTOR).clamp(min=VELOCITY_FLOOR)
        self.register_buffer("vmax", vmax.to(device), persistent=False)                       # (2, N) m/s
        if UGRID:       # the corner (U-point) velocities: the wet corners and CICE's cell areas (vbound/cice_areas.pt)
            c = joint.step.coupler
            umask = torch.load(stats, weights_only=False)["umask"].to(device)
            self.register_buffer("umask", umask.double(), persistent=False)                     # (N,) at the cells
            self.register_buffer("umask_g", c.to_grid(umask.float()[None, None])[0, 0], persistent=False)   # (H, W)
            ar = torch.load(Path(__file__).parent / "vbound" / "cice_areas.pt", weights_only=False)
            self.register_buffer("tarea", ar["tarea"].float().to(device), persistent=False)
            self.register_buffer("uarea", ar["uarea"].float().to(device), persistent=False)
        if ETA:
            self.eta_norm = EtaNorm(device)
            ar = torch.load(Path(__file__).parent / "vbound" / "cice_areas.pt", weights_only=False)
            self.register_buffer("dxt", ar["dxt"].float().to(device), persistent=False)
            self.register_buffer("dyt", ar["dyt"].float().to(device), persistent=False)
            # MOM's depth on the ocean cells, for its z* top-cell thickness (melt potential, exact/meltpot_eta.py)
            import numpy as np, netCDF4
            tm = np.flatnonzero(np.load(Path(__file__).parent / "vbound" / "tmask.npy").ravel())
            with netCDF4.Dataset(T.ROOT / "rerun_step" / "output000" / "ocean" / "ocean_grid.nc") as g:
                ht = np.asarray(g["ht"][:].filled(0), dtype=np.float64).ravel()[tm]
            self.register_buffer("ht", torch.from_numpy(ht).to(device), persistent=False)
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
        noise_ice, noise_ocean = (self.noise(B, H, W, last2.device) for _ in range(2))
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

    # -----------------------------------------------------------------------------------------------------
    @staticmethod
    def noise(B, H, W, device):
        return torch.randn(B, T.NOISE_CHANNELS, H, W, device=device)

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
        m1_melt = m1
        slope = ice.ocean_mean[5:7][None, :, None].expand(B, 2, sst.shape[-1])
        if ETA:         # blocks holds eta's last two steps (B, 2, H, W) z: its slope at the end of s-1, as CICE gets it
            em, es = self.eta_norm.stats(steps - 1)
            eta = c.at_ocean(blocks[:, 1:2].float())[:, 0].double() * es + em                           # (B, N) m
            slope = self.eta_slope(eta)
            # the melt potential's top-cell mass at the end of s-1: MOM's z* (vertical_coordinate = 'zstar'), rho0 dzt0
            # (1 + eta / ht), dzt0 2.3035 m (exact/meltpot_eta.py: CICE's frzmlt to 4e-7 in January; the monthly mean
            # mass 7.8e-4). The restoring and the frazil keep the monthly mass the prepared residuals were made with
            m1_melt = (RHO0_MOM * DZT0_MOM * (1.0 + eta / self.ht[None])).float()
        # uncapped, as MOM sends it (CICE's frzmlt_1 = this to 1e-3, its -200 W/m2 meltlimit is CICE's own: exact/meltpot.py)
        melt = (nat.FREEZING_SLOPE * sss - sst) * nat.CP0 * m1_melt / nat.STEP_SECONDS
        frzmlt = torch.where(frazil_prev > 0, frazil_prev, torch.minimum(melt, torch.zeros_like(melt)))
        partner = torch.cat([torch.stack([sst, sss, u, v, frzmlt], 1), slope], 1)
        with torch.autocast("cuda", enabled=False):
            ice_new, ice_flux, split = self._ice(ice_prev.float(), ice_cur.float(), atm9.float(), partner.float(),
                                                 joint.step_in_year(steps), noise_ice)
        if UGRID:       # CICE's ice-ocean stress, computed (exact/closures.py, t2*.py: 1e-7 of CICE's own)
            ice_new = torch.cat([ice_new[:, :16], ice_new[:, 16:18] * self.umask.float(), ice_new[:, 18:]], 1)
            ice_flux = torch.cat([ice_flux[:, :4], self.ice_ocean_stress(ice_cur, ice_new, u, v)], 1)
        # CICE's heat flux to the ocean (fhocn_ai, W/m2 of cell) within the bounds CICE's own per-step output keeps
        # (exact/fhocn2.py, January 1970, 2.5 M ice cell-steps): never positive (none > 1e-6), and no more negative than
        # the melt potential MOM sent (uncapped; 99.96% within 5 W/m2 of it; where MOM sends frazil, >= -5 for 99%).
        # Until the enthalpy rerun lets it be computed (2026-12-16)
        melt_raw = (nat.FREEZING_SLOPE * sss - sst) * nat.CP0 * m1_melt / nat.STEP_SECONDS
        # and CICE's meltlimit (-200 W/m2: fhocn_ai below it in 0.15% of melt cells, exact/meltpot.py)
        fh_lo = torch.minimum(melt_raw, torch.zeros_like(melt_raw)).clamp(min=T.MELT_CAP) - FHOCN_SLACK
        ice_flux = torch.cat([ice_flux[:, :2], torch.minimum(torch.maximum(ice_flux[:, 2:3], fh_lo[:, None]),
                                                             torch.zeros_like(ice_flux[:, 2:3])), ice_flux[:, 3:]], 1)
        a = ice_cur[:, icep.A].sum(1).clamp(0, 1).float()
        surface = ocean[:, nat.SURFACE_FOR_COUPLER]
        ocean2 = (c.at_ocean(last2[:, :6]).double() * std_2 + mean_2).float()                  # end of s-2
        if UGRID:       # the bulk formulae's currents on the tracer cells, as the tracer-cell data had them (native.u_to_t)
            ocean2 = torch.cat([ocean2[:, :4], self.u_to_t(ocean2[:, 4:6])], 1)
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
        if HEAT_V4:     # rest's 6th channel: nonpme (full.Data, ugrid/prep_heat_v4.py)
            nonpme, rest = rest[:, 5].float(), rest[:, :5]
        fluxes = rest.float() + add
        if HEAT_V4:
            # (a) the snowfall melting in open water, MOM's fprec_melt_heat (CICE's merge leaves it out; step s-1's
            # record as the rest of CICE's open-water terms): -Lf (1 - a) prsn, exact/heat_merge.py 3% -> 0.2% of the
            # heat poleward of 55 deg; (b) the heat of the freshwater flux, MOM's sfc_hflux_pme = cp0 pme_net SST
            # (0 C reference), pme_net = the step's freshwater flux - nonpme (river), SST_FOR_PME the timing checked
            # in prep_heat_v4.py
            snow_melt = -LF_SNOW * (1 - a) * prev[:, 8] / 86400.0
            pme_heat = CP0_MOM * SST_FOR_PME(sst) * (fluxes[:, 1] - nonpme)
            fluxes = torch.cat([fluxes[:, :1] + (snow_melt + pme_heat)[:, None], fluxes[:, 1:]], 1)
        forcing = c.to_grid(((fluxes - flux_mean_all) / norm.flux_scale[None, :, None]).float())
        # no memory (joint_nomem, 2026-12-15): the block means are the latest state, so they carry nothing
        prior = torch.cat([last2[:, 6:], last2[:, 6:], last2], dim=1)
        pred, frazil, trimmed = self._ocean(prior, forcing, steps, fluxes, a, m1.double(), noise_ocean,
                                            mean_all, std_all, mean_b, std_b, flux_mean_all, blocks if ETA else None,
                                            frazil_prev)
        return pred, ice_new, ice_flux, split, frazil.float(), trimmed, mean_all, std_all

    # -----------------------------------------------------------------------------------------------------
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
        return (a1[:, None] * c.at_ocean(t)).clamp(-STRESS_BOUND, STRESS_BOUND)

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
        x = x.clamp(-Z_BOUND, Z_BOUND)      # the networks' inputs within +-Z_BOUND sigma (float16 overflow, 2026-12-16)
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
        # CICE's new ice in open water (ice_therm_itd.F90 add_new_ice): the ocean's frazil heat freezes vnew = frzmlt dt /
        # (rho_i L) of ice, spread over the open water at no less than hfrazilmin: area vnew / max(vnew / a0, hfrazilmin),
        # in category 1. The network's category-1 area growth is at least that (joint_aug, 2026-12-16: the free runs'
        # winter ice cover did not close; from ACCESS-OM2's state the emulator's Arctic area grew 0.004 M km2 in
        # 30 December days against CICE's 0.78)
        vnew = ocean[:, 4].double().clamp_min(0) * icep.DT / (RHO_ICE * L_FRESH)
        open_water = (1 - ext[:, A].sum(1)).clamp_min(0)
        anew = torch.where(open_water > 1e-6, vnew / torch.maximum(vnew / open_water.clamp_min(1e-6),
                                                                  torch.full_like(vnew, HFRAZILMIN)), torch.zeros_like(vnew))
        thermo = thermo.double()
        d = getattr(self, "diag", None)
        if d is not None:
            d["new_area"] = d.get("new_area", 0) + (anew - thermo[:, 0]).clamp_min(0)
        if ICE_RULE:
            thermo = torch.cat([torch.maximum(thermo[:, :1], anew[:, None]), thermo[:, 1:]], 1)
        # ice and snow grow only on ice that is there (new ice: the frazil's, below): without it the network's small
        # positive changes over open water piled up as volume without area, 96% of joint_u3's ice (exact/ice_runaway.py)
        there = ext[:, A].sum(1, keepdim=True) > AREA_GROWS
        thermo = torch.where(there, thermo, thermo.clamp(max=0))
        ridge = torch.where(there, ridge, torch.zeros_like(ridge))
        if NEWICE:      # CICE's add_new_ice, exact (exact/newice.py: volume 4e-8, area 7.5e-5): category 1 gains
            # anew of area and vnew of volume on top of the network's change of the existing ice
            thermo = torch.cat([thermo[:, :1] + anew[:, None], thermo[:, 1:5], thermo[:, 5:6] + vnew[:, None],
                                thermo[:, 6:]], 1)
        thermo = torch.maximum(thermo, -(ext + ridge.double()))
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
        if REBIN:
            ext_new = rebin(ext_new)
        # CICE's zap_small_areas: what is left in a cell without ice area goes to the ocean, as melt (in thermo, so the
        # fresh water and salt fluxes below carry it)
        gone = torch.where(ext_new[:, A].sum(1, keepdim=True) < AREA_ZAP, ext_new, torch.zeros_like(ext_new))
        ext_new, thermo = ext_new - gone, thermo - gone
        rest = cur[:, 15:] + o[:, 60:63] * ts[:, 15:]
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
    def _ocean(self, prior, forcing_z, steps, fluxes, aice, top_mass, noise, mean_all, std_all, mean_b, std_b,
               flux_mean_all, eta2=None, frazil_prev=None):
        """train.JointStep.forward (NativeStep.forward with the frazil), the normalisation given"""
        step = self.step
        c = step.coupler
        n = step.n_prognostic
        latest = prior[:, -n:]
        x = torch.cat([prior, forcing_z] + ([eta2.to(prior.dtype)] if eta2 is not None else []), dim=1)
        x = x.clamp(-Z_BOUND, Z_BOUND)      # (as the ice network's)
        mask = c.mask.to(dtype=x.dtype)[None, None]
        output = step.network.tendency_network.unet(torch.cat([x, noise.to(x.dtype)], 1).contiguous(
            memory_format=torch.channels_last), mask).float()
        scale = c.normalisation.tendency_std.to(latest.dtype)[None, :, None, None]
        stepped = latest + scale * output[:, :n]
        sst, sss = (c.at_ocean(stepped[:, [v]]).double()[:, 0] * std_all[:, v] + mean_all[:, v] for v in (2, 3))
        d = getattr(self, "diag", None)          # diagnostics (eager only, diag/sst_budget.py): the SST/SSS change by term
        if d is not None:
            prev = [c.at_ocean(latest[:, [v]]).double()[:, 0] * std_b[:, v].double() + mean_b[:, v].double() for v in (2, 3)]
            mark = lambda name: d.__setitem__(name, d.get(name, 0) + torch.stack([sst, sss], 1) - d["_last"])
            d["_last"] = torch.stack(prev, 1)
            mark("network")
            d["_last"] = torch.stack([sst, sss], 1)
        month = (torch.remainder(steps.double() / nat.STEPS_PER_DAY, 365.2425) / (365.2425 / 12)).long().clamp(0, 11)
        h = step.surface_depth[month]
        anomaly = fluxes.double() - flux_mean_all.double()
        heat, freshwater, salt = (anomaly[:, k] for k in (0, 1, 4))
        sst = sst + nat.STEP_SECONDS * heat / (nat.RHO0 * nat.CP0 * h)
        sss = sss + nat.STEP_SECONDS * (salt - sss * freshwater) / (nat.RHO0 * h)
        if d is not None:
            mark("flux"); d["_last"] = torch.stack([sst, sss], 1)
        col_anomaly = c.at_ocean(latest[:, nat.COLUMNS]).double() * std_b[:, nat.COLUMNS].double()
        col_mean = col_anomaly / (nat.RHO0 * step.tie_depth) * torch.tensor([1 / nat.CP0, 1.0], dtype=torch.float64,
                                                                             device=col_anomaly.device)[None, :, None]
        k, rate = step.tie_k[month], step.tie_w[month] * (nat.STEP_SECONDS / (TIE_DAYS * nat.DAY_SECONDS))
        rate = rate * (0.0 if "tie" in ABLATE else 1.0)
        sst = sst + rate[:, 0] * (k[:, 0] * col_mean[:, 0] - (sst - mean_all[:, 2].double()))
        sss = sss + rate[:, 1] * (k[:, 1] * col_mean[:, 1] - (sss - mean_all[:, 3].double()))
        if d is not None:
            mark("tie"); d["_last"] = torch.stack([sst, sss], 1)
        lo, hi = step.surface_lo[month], step.surface_hi[month]
        if UGRID:       # the frazil from the SST before the climatological bounds, which ate it (review 2026-12-16)
            frazil = torch.relu(nat.FREEZING_SLOPE * sss - sst) * nat.CP0 * top_mass / nat.STEP_SECONDS
            sst = torch.maximum(sst, nat.FREEZING_SLOPE * sss)
        # the clamps and the tie stay (2026-12-16 ablations: without them free runs blew up 160-1000 days sooner)
        if "clamps" not in ABLATE:
            sst, sss = torch.clamp(sst, lo[:, 0], hi[:, 0]), torch.clamp(sss, lo[:, 1], hi[:, 1])
        if not UGRID:
            frazil = torch.relu(nat.FREEZING_SLOPE * sss - sst) * nat.CP0 * top_mass / nat.STEP_SECONDS
        sst = torch.maximum(sst, nat.FREEZING_SLOPE * sss)
        aice = aice.double()
        ceiling = nat.FREEZING_SLOPE * sss + nat.ICE_MARGIN[0] + nat.ICE_MARGIN[1] * (1 - aice)
        sst = torch.where(aice >= nat.ICE_LIMIT_FROM, torch.minimum(sst, ceiling), sst)
        if d is not None:
            mark("clamps"); d["steps"] = d.get("steps", 0) + 1
        sst_z = c.to_grid(((sst - mean_all[:, 2]) / std_all[:, 2])[:, None].to(stepped.dtype))
        sss_z = c.to_grid(((sss - mean_all[:, 3]) / std_all[:, 3])[:, None].to(stepped.dtype))
        mean, std = mean_all[:, nat.COLUMNS].double(), std_all[:, nat.COLUMNS].double()
        mean_before, std_before = mean_b[:, nat.COLUMNS].double(), std_b[:, nat.COLUMNS].double()
        col_fluxes = fluxes[:, nat.COLUMN_FLUXES]
        if FRAZIL_NOW and frazil_prev is not None:
            # MOM's frazil heats the column in the step that makes it (its frazil_3d_int_z of step s is in step s's
            # heat): the column gets this step's frazil, not the step before's (the coupler's heat carries frazil(s-1))
            col_fluxes = torch.cat([col_fluxes[:, :1] + (frazil - frazil_prev.double())[:, None], col_fluxes[:, 1:]], 1)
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
        if "limiter" in ABLATE:
            room_up, room_down = torch.full_like(room_up, 1e30), torch.full_like(room_down, 1e30)
        out_east, out_north, out_fold, trimmed = step.faces.limit(
            *step.faces.transports(output[:, nat.COLUMNS], output[:, nat.FACES], c.to_grid(cell_scale)),
            room_up, room_down)
        network = c.at_ocean(step.faces.converge(out_east, out_north, out_fold)) / area
        column = rest + network
        columns_z = c.to_grid(((column - mean) / std).to(stepped.dtype))
        uv = c.at_ocean(stepped[:, 4:]).double() * std_all[:, 4:6].double() + mean_all[:, 4:6].double()
        if "vbound" not in ABLATE:
            uv = torch.clamp(uv, -self.vmax, self.vmax)
        if UGRID:
            uv = uv * self.umask
        if self.vel_project:
            import bgrid
            uv = bgrid.project(uv, self.bgrid_op)
        if CHK_DAMP_DAYS > 0:       # the checkerboard damping (CHK_DAMP_DAYS, below)
            uv = uv - checker_part(c.to_grid(uv.float()), c.to_grid(torch.ones_like(uv[:1, :1]).float())[0, 0] > 0,
                                   c).double() * (nat.STEP_SECONDS / (CHK_DAMP_DAYS * nat.DAY_SECONDS))
        if GRID_DAMP_DAYS > 0:      # the B-grid round-trip damping (GRID_DAMP_DAYS, below)
            wet = c.to_grid(torch.ones_like(uv[:1, :1]).float())[0, 0] > 0
            g = c.to_grid(uv.float())
            uv = uv + c.at_ocean(bgrid_roundtrip(g, wet) - g).double() * (
                nat.STEP_SECONDS / (GRID_DAMP_DAYS * nat.DAY_SECONDS))
        uv_z = c.to_grid(((uv - mean_all[:, 4:6].double()) / std_all[:, 4:6].double()).to(stepped.dtype))
        out = torch.cat([columns_z, sst_z, sss_z, uv_z], 1)
        if eta2 is not None:    # eta's step: its z at s-1 + the network's 9th output x its step scale (ocean only)
            eta_z = (eta2[:, 1:2].float() + self.eta_norm.tend * output[:, nat.NETWORK_OUTPUTS:nat.NETWORK_OUTPUTS + 1]) * mask
            out = torch.cat([out, eta_z.to(out.dtype)], 1)
        return out, frazil, c.at_ocean(trimmed.double()).sum(0)


# the SST (SSS) tie to the column (nat.SURFACE_TIE_DAYS = 30 by default); TIE_DAYS env: diagnostics (diag tie test, 2026-12-16)
# ablations (free runs, diagnostics: ABLATE=limiter,clamps,tie,vbound switches those off; 2026-12-16)
ABLATE = set(filter(None, os.environ.get("ABLATE", "").split(",")))
# off: in the free runs it filled both hemispheres (N 22, S 24 M km2 in January), 2026-12-16 -- the emulator's frazil
# heat is not CICE's frzmlt; to be redone
ICE_RULE = os.environ.get("ICE_RULE") == "1"      # ICE_RULE=1: free-run test of it (2026-12-16)
RHO_ICE, L_FRESH, HFRAZILMIN = 917.0, 3.34e5, 0.05
RHO_W, DRAGIO = 1026.0, 0.00536     # CICE: rhow, dragio (cice_in.nml)
# UGRID=1 (2026-12-16): surface u, v of ocean and ice at MOM's / CICE's corners (U-points; native/ugrid, ice/ugrid),
# the ice-ocean stress from CICE's drag, the frazil before the SST bounds (full.Data reads the corner files)
UGRID = os.environ.get("UGRID") == "1"
RHO_SNOW = 330.0        # CICE rhos (kg/m3)
AREA_GROWS, AREA_ZAP = 1e-3, 1e-5     # ice fraction: above it the ice grows; below it what is left melts (_ice)
# v4 heat (items 4, 5, 2026-12-16): needs full.py's rest with nonpme, native/ugrid/rest_heat_v4_YYYY.pt
HEAT_V4 = os.environ.get("HEAT_V4", "1") == "1"
LF_SNOW, CP0_MOM = 3.337e5, 3992.10322329649
SST_FOR_PME = lambda sst_end_prev: sst_end_prev      # MOM's SST at the end of step s-1 (the step's start)
RHO0_MOM, DZT0_MOM = 1035.0, 2.3035     # MOM's rho0 (kg/m3) and its top cell's thickness at rest (m; exact/meltpot_eta.py)
# bounds against float16 overflow (2026-12-16 debug: inputs of 600-2400 sigma, from ocean corner velocities at the
# 11 m/s bound making drag stresses of ~100 N/m2, overflowed the convolutions' weight gradients -> NaN):
Z_BOUND = 50.0          # the ocean and ice networks' inputs, in standard deviations
STRESS_BOUND = 15.0     # N/m2, the ice-ocean stress: 3 x the largest CICE strocnT (4.48) and MOM tau (5.98) of 1990
NANCHK, NANCHK_LEFT = os.environ.get("NANCHK") == "1", [5]
FHOCN_SLACK = 5.0          # W/m2: fhocn_ai's lower bound below the melt potential (see FastJoint._core)      # CICE: rhoi, Lfresh (J/kg), hfrazilmin (m)
# column augmentation (training only): on AUG_P of the samples, a smooth random anomaly (amplitude log-uniform in
# AUG_SIGMA z-scores: joint_nomem's drifted columns sit at |z| median 3.6, p90 39, p99 374; scales of
# AUG_SCALE cells, x (1 - w)^2 with w the tie's fit to ACCESS-OM2: little where SST does follow the column) added to the
# start's column heat and salt and to every day's target columns; the target SST unchanged. Teaches that a column
# anomaly does not drive the surface (joint_nomem's free runs: a warm column -> the network cooled SST, 2026-12-16)
AUG_P, AUG_SIGMA, AUG_SCALE = float(os.environ.get("AUG_P", "0.5")), (0.5, 50.0), 20
TIE_DAYS = float(os.environ.get("TIE_DAYS", nat.SURFACE_TIE_DAYS))
# checkerboard augmentation (training only, 2026-12-16): on CHK_AUG_P of the samples, a 2-grid-point checkerboard
# ((-1)^(i+j)) added to the start's surface velocities (both of last2's steps), rms amplitude log-uniform in CHK_AUG_MS
# m/s, x a smooth random envelope (AUG_SCALE cells, rms 1, at most 2) x 3 within 2 cells of land (the free runs' checkerboard: 0.1 m/s open
# ocean, 0.3 at the coasts by year 4-7); the targets unchanged: teaches the network to remove one (ACCESS-OM2's
# velocities, means of B-grid corner velocities, hold none, so it never saw one; the free runs grow it unchecked)
CHK_AUG_P, CHK_AUG_MS = float(os.environ.get("CHK_AUG_P", "0")), (0.003, 0.1)   # off by default: taught nothing (2026-12-16)
CHECKER_WEIGHT = float(os.environ.get("CHECKER_WEIGHT", "0"))   # the checkerboard loss (2026-12-16), below; off by default: no effect
CHECKER_LOG = []
# checkerboard damping (2026-12-16): each step, the 2-grid-point checkerboard part of the surface u, v (checker_part)
# relaxed away on a CHK_DAMP_DAYS time scale (0: off). The stability test found the mode neutral (an injected one left
# x1.01 after a day, x1.03-1.09 after 30, in every model: the residual step carries what the network ignores), so it
# accumulates in the free runs; ACCESS-OM2's velocities (B-grid corner means) hold none, so this removes nothing real.
CHK_DAMP_DAYS = float(os.environ.get("CHK_DAMP_DAYS", "0"))


# B-grid round-trip damping (2026-12-16): each step the surface u, v relaxed towards their round trip through MOM's
# corners (bgrid_roundtrip: each wet corner the mean of its 4 tracer cells, then each tracer cell the mean of its wet
# corners, as native.u_to_t) on a GRID_DAMP_DAYS time scale (0: off). The round trip removes every 2-grid-point
# pattern (checkerboard, row and column stripes: none of them in ACCESS-OM2's u_to_t velocities) and damps 4-cell
# features by a quarter; the checkerboard damping alone let row stripes grow (u 0.011 -> 0.17 m/s in 6 years).
GRID_DAMP_DAYS = float(os.environ.get("GRID_DAMP_DAYS", "0"))


# CICE's category bounds (iceh NCAT, kcatbound=0) and its rebin (ice_itd.F90): a category whose mean thickness is
# above its upper bound moves whole into the next, upward from category 1; then one whose thickness is at or below the
# lower bound moves whole into the one below, downward. CICE's own output never leaves the bounds (exact/categories.py);
# the free runs had 85-97% of categories 2-5 outside them (2026-12-16)
HIN_MAX = (0.6445072, 1.391433, 2.470179, 4.567288)
NEWICE = os.environ.get("NEWICE") == "1"
# ETA=1 (2026-12-16): MOM's sea-surface height a 7th ocean variable (native/ugrid/eta_YYYY.pt; its statistics
# ugrid/fit_norm_eta.py): the ocean network gets its last two steps (z) and predicts its change; the ice gets its slope
# (CICE's sea-surface tilt force; the joint step had held it at one constant: exact/tilt.py, up to the ocean drag's size)
ETA = os.environ.get("ETA") == "1"
FRAZIL_NOW = os.environ.get("FRAZIL_NOW") == "1"
# UGRID_TAU=1: the ocean network's stress input on MOM's corners (the merged stress by stress_grid_u, the residual
# ugrid/prep_tau_u.py), not averaged back onto the t-cells (2026-12-16)
UGRID_TAU = os.environ.get("UGRID_TAU") == "1"        # the column's frazil in its own step (2026-12-16)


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
REBIN = os.environ.get("REBIN") == "1"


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


def bgrid_roundtrip(x, wet_cells):
    """x (B, C, H, W) tracer-cell field -> its round trip through the B-grid corners (B, C, H, W): corner (j, i) (the
    north-east corner of cell (j, i)) wet where cells (j, i), (j, i+1), (j+1, i), (j+1, i+1) all are, the mean of the
    four; each cell the mean of its wet corners (j, i), (j, i-1), (j-1, i), (j-1, i-1); a cell with none keeps x.
    Periodic in longitude; the top row has no corners to its north (the tripole fold is not crossed)."""
    g = wet_cells.to(x.dtype).expand_as(x)                                          # all 4-D (inductor)
    east = lambda a: torch.roll(a, -1, -1)
    north = lambda a: torch.cat([a[..., 1:, :], torch.zeros_like(a[..., :1, :])], -2)
    cw = g * east(g) * north(g) * north(east(g))                                    # wet corners (H, W)
    corner = (x + east(x) + north(x) + north(east(x))) / 4 * cw
    west = lambda a: torch.roll(a, 1, -1)
    south = lambda a: torch.cat([torch.zeros_like(a[..., :1, :]), a[..., :-1, :]], -2)
    tot = corner + west(corner) + south(corner) + south(west(corner))
    n = cw + west(cw) + south(cw) + south(west(cw))
    return torch.where(n > 0, tot / n.clamp(min=1), x) * g


def checker_part(x, wet_cells, c):
    """x (B, C, H, W) on the grid -> its checkerboard part at the ocean cells (B, C, N): each 2x2 block of ocean
    cells' mean of (-1)^(i+j) x, averaged over the blocks a cell is in, x (-1)^(i+j)"""
    H, W = x.shape[-2:]
    sign = 1.0 - 2.0 * ((torch.arange(H, device=x.device)[:, None] + torch.arange(W, device=x.device)[None]) % 2)
    g = wet_cells.float()
    wet = g[:-1, :-1] * g[1:, :-1] * g[:-1, 1:] * g[1:, 1:]
    s = x * sign
    blk = (s[..., :-1, :-1] + s[..., 1:, :-1] + s[..., :-1, 1:] + s[..., 1:, 1:]) / 4 * wet
    pad = lambda b: torch.nn.functional.pad(b, (1, 1, 1, 1))
    tot = lambda b: b[..., :-1, :-1] + b[..., 1:, :-1] + b[..., :-1, 1:] + b[..., 1:, 1:]
    amp = tot(pad(blk)) / tot(pad(wet)).clamp(min=1.0)
    return c.at_ocean(amp * sign * g)


def configure():
    """re-read the settings that come from the environment (worker.py, via full.configure)"""
    global ABLATE, AUG_P, TIE_DAYS, CHK_AUG_P, CHECKER_WEIGHT, CHK_DAMP_DAYS, GRID_DAMP_DAYS
    GRID_DAMP_DAYS = float(os.environ.get("GRID_DAMP_DAYS", "0"))
    CHK_DAMP_DAYS = float(os.environ.get("CHK_DAMP_DAYS", "0"))
    ABLATE = set(filter(None, os.environ.get("ABLATE", "").split(",")))
    AUG_P = float(os.environ.get("AUG_P", "0.5"))
    TIE_DAYS = float(os.environ.get("TIE_DAYS", nat.SURFACE_TIE_DAYS))
    CHK_AUG_P = float(os.environ.get("CHK_AUG_P", "0"))
    CHECKER_WEIGHT = float(os.environ.get("CHECKER_WEIGHT", "0"))        # its detached values on the gradient days, read (and cleared) by full.py
BIAS_WEIGHT = 1.0       # the bias loss, at every cell: on each gradient day the day's mean error of each cell and variable
                        # over the global batch (every GPU's starts and members; ocean in z, ice state in its std
                        # units), squared, area-weighted, the mean over variables (ice x ICE_WEIGHT). What is systematic
                        # (a drift's start: a small error of one sign everywhere, which the mean squared error barely
                        # sees) survives the mean over 256 starts; what is random does not. No cells singled out.


def column_anomaly(joint, days, n_members, device):
    """the augmentation's column heat and salt anomalies (B, 2, N), physical: smooth random fields on AUG_P of the
    samples (the same for a sample's ensemble members), zero on the rest"""
    c, step = joint.step.coupler, joint.step
    B = len(days); b = B // n_members
    H, W = c.mask.shape[-2:]
    coarse = torch.randn(b, 2, max(H // AUG_SCALE, 2), max(W // AUG_SCALE, 2), device=device)
    field = torch.nn.functional.interpolate(coarse, size=(H, W), mode="bicubic", align_corners=False)
    on = (torch.rand(b, device=device) < AUG_P).float()[:, None, None]
    lo, hi = math.log(AUG_SIGMA[0]), math.log(AUG_SIGMA[1])
    amp = torch.exp(lo + (hi - lo) * torch.rand(b, device=device))[:, None, None]
    z = c.at_ocean(field).double() * amp * on * ((1 - step.tie_w.mean(0)) ** 2)[None]     # (b, 2, N)
    z = z.repeat_interleave(n_members, 0)
    _, std = c.normalisation.state(torch.as_tensor(days, device=device) * nat.STEPS_PER_DAY - 1)
    return z * std[:, :2].double()


def checker_anomaly(joint, days, n_members, device):
    """the checkerboard augmentation's velocity anomaly (B, 2, H, W), in m/s"""
    c = joint.step.coupler
    B = len(days); b = B // n_members
    H, W = c.mask.shape[-2:]
    g = c.to_grid(torch.ones(1, 1, len(c.cell_area), device=device))[0, 0] > 0
    land = (~g).float()[None, None]
    coast = torch.nn.functional.max_pool2d(land, 5, stride=1, padding=2)[0, 0] * g        # ocean within 2 cells of land
    sign = 1.0 - 2.0 * ((torch.arange(H, device=device)[:, None] + torch.arange(W, device=device)[None]) % 2)
    coarse = torch.randn(b, 2, max(H // AUG_SCALE, 2), max(W // AUG_SCALE, 2), device=device)
    env = torch.nn.functional.interpolate(coarse, size=(H, W), mode="bicubic", align_corners=False).abs()
    env = (env / env.pow(2).mean((-2, -1), keepdim=True).sqrt()).clamp(max=2.0)
    on = (torch.rand(b, device=device) < CHK_AUG_P).float()[:, None, None, None]
    lo, hi = math.log(CHK_AUG_MS[0]), math.log(CHK_AUG_MS[1])
    amp = torch.exp(lo + (hi - lo) * torch.rand(b, device=device))[:, None, None, None]
    x = env * amp * on * sign * (1 + 2 * coast) * g
    return x.repeat_interleave(n_members, 0)


def ice_fields(state):
    """the ice state's spectral-loss fields (B, 5, N): total concentration, ice and snow volume, u, v"""
    return torch.stack([state[:, icep.A].sum(1), state[:, icep.V].sum(1), state[:, icep.S].sum(1),
                        state[:, icep.U], state[:, icep.VV]], 1)


def checker_loss(day_z, wet):
    """the 2-grid-point checkerboard of the daily-mean surface velocities (z), over 2x2 blocks of ocean cells: mean
    square of the block mean of (-1)^(i+j) x. ACCESS-OM2's is ~0 (u, v are means of B-grid corner velocities, which
    cannot hold one); the free runs grow one from ~1e-3 to 0.1-0.3 m/s in 2-7 years (coasts first). (2026-12-16)"""
    x = day_z[:, 4:6]
    H, W = x.shape[-2:]
    sign = 1.0 - 2.0 * ((torch.arange(H, device=x.device)[:, None] + torch.arange(W, device=x.device)[None]) % 2)
    s = x * sign
    blk = (s[..., :-1, :-1] + s[..., 1:, :-1] + s[..., :-1, 1:] + s[..., 1:, 1:]) / 4
    return (blk.pow(2) * wet).sum() / (wet.sum() * blk.shape[0] * blk.shape[1])


def window(joint, data, loader, days, n_days, grad_days, losses, mask, area, device, n_members=1, backward=None,
           recompute=True, world=1):
    """train.window, with each gradient day's backward run at the end of that day (backward(loss): e.g. the
    GradScaler's scale(loss).backward(); gradients add up in .grad) instead of one backward through every gradient day
    at the window's end: a gradient day starts from a detached state, so its graph is its own, and only one day's
    graph is held at a time. recompute=False keeps the day's whole graph instead of recomputing each step in
    backward. The ice loss has the ocean's spectral term too (losses[1], with its weight, on ice_fields). On the
    gradient days the bias loss (BIAS_WEIGHT): the global batch's mean error comes from an all-reduce over the `world`
    GPUs (every GPU must have the same gradient days), and each GPU's term carries the exact gradient of its part
    (2 m . e / n, x world for the gradient average). -> (the gradient days' mean loss, detached; every day's (ocean,
    ice) loss; the gradient days' mean bias loss, detached)."""
    c = joint.step.coupler
    memory = data.true_start(days, c.to_grid)
    aug = None
    if torch.is_grad_enabled() and AUG_P > 0:
        aug = column_anomaly(joint, days, n_members, device)               # (B, 2, N) physical, or zeros
        _, std0 = c.normalisation.state(torch.as_tensor(days, device=device) * nat.STEPS_PER_DAY - 1)
        dz = c.to_grid((aug / std0[:, :2]).float())
        last2 = memory.last2.clone()
        last2[:, [0, 1]] += dz.to(last2.dtype); last2[:, [6, 7]] += dz.to(last2.dtype)
        memory = nat.NativeMemory(last2, memory.ring, memory.day_sum, memory.phase)
    if torch.is_grad_enabled() and CHK_AUG_P > 0:
        _, std0 = c.normalisation.state(torch.as_tensor(days, device=device) * nat.STEPS_PER_DAY - 1)
        dv = c.to_grid(c.at_ocean(checker_anomaly(joint, days, n_members, device)).double() / std0[:, 4:6].double())
        last2 = memory.last2.clone()
        last2[:, [4, 5]] += dv.to(last2.dtype); last2[:, [10, 11]] += dv.to(last2.dtype)
        memory = nat.NativeMemory(last2, memory.ring, memory.day_sum, memory.phase)
    last2_ice, frazil, parts = data.ice_start(days, device)
    eta2 = data.eta_start(days, c.to_grid) if ETA else None                         # (B, 2, H, W) z
    ice_prev, ice_cur = last2_ice[:, :18], last2_ice[:, 18:]
    area_w = (joint.ice.area / joint.ice.area.sum()).float()[None, None]
    grad_loss, every, carry, biases = 0.0, [], None, []
    w_spec, spectral = losses[1]
    w_cell = (c.cell_area / c.cell_area.sum()).float()                 # (N,) the bias loss's area weights
    g = c.to_grid(torch.ones(1, 1, len(c.cell_area), device=device))[0, 0] > 0
    wet = (g[:-1, :-1] & g[1:, :-1] & g[:-1, 1:] & g[1:, 1:]).float()   # 2x2 blocks of ocean cells
    loader.request(days)
    for day in range(n_days):
        day_inputs = loader.get()
        if day + 1 < n_days:
            loader.request(days + day + 1)
        with_grad = day in grad_days and torch.is_grad_enabled()
        if with_grad:
            memory = memory.detach()
            ice_prev, ice_cur, frazil, parts = (x.detach() for x in (ice_prev, ice_cur, frazil, parts))
            eta2 = eta2.detach() if eta2 is not None else None
        blocks = eta2 if ETA else memory.ring.unflatten(1, (2, nat.MEMORY_BLOCK_DAYS)).mean(2)
        day_sum, st_sum, fl_sum, sp_sum, eta_sum = 0.0, 0.0, 0.0, 0.0, 0.0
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
                if ETA:
                    eta_new, pred = pred[:, 6:7], pred[:, :6]
                    eta2 = torch.cat([eta2[:, 1:], eta_new.to(eta2.dtype)], 1)
                    blocks = eta2
                    em, es = joint.eta_norm.stats(inputs["steps"])
                    eta_sum = eta_sum + c.at_ocean(eta_new)[:, 0].double() * es + em
                day_sum = day_sum + c.physical(c.at_ocean(pred).double(), inputs["steps"])
                st_sum, fl_sum, sp_sum = st_sum + ice_new, fl_sum + ice_flux, sp_sum + split
                memory = memory.advance(pred, inputs["steps"], c)
                ice_prev, ice_cur, parts = ice_cur, ice_new, ice_flux
            mean, std = c.normalisation.state(inputs["steps"] - nat.STEPS_PER_DAY // 2)
            day_z = c.to_grid(((day_sum / nat.STEPS_PER_DAY - mean) / std).float())
            truth = data.day_z(days + day)
            if aug is not None:
                truth = truth.clone(); truth[:, :2] += (aug / std[:, :2]).to(truth.dtype)
            truth = c.to_grid(truth)
            ocean_loss = sum(w * fn(pred_t=day_z, target_t=truth, mask=mask, area=area, n_members=n_members)
                             for w, fn in losses)
            if ETA:     # eta as a 7th variable of the field term (the 6 others' mean, then 7 equal weights)
                em, es = joint.eta_norm.stats(inputs["steps"] - nat.STEPS_PER_DAY // 2)
                eta_day = c.to_grid(((eta_sum / nat.STEPS_PER_DAY - em) / es)[:, None].float())
                eta_truth = c.to_grid(data.eta_day_z(days + day)[:, None])
                eta_loss = losses[0][1](pred_t=eta_day, target_t=eta_truth, mask=mask, area=area, n_members=n_members)
                ocean_loss = (6 * ocean_loss + eta_loss) / 7
            truth_ice = day_inputs["ice_truth"].clone()
            truth_ice[:, 24:28] /= nat.STEPS_PER_DAY
            st_mean = st_sum / nat.STEPS_PER_DAY
            ice_loss = T.ice_day_loss(joint.ice, st_mean, fl_sum / nat.STEPS_PER_DAY,
                                      sp_sum / nat.STEPS_PER_DAY, truth_ice, area_w, n_members)[0]
            ice_loss = ice_loss + w_spec * spectral(pred_t=c.to_grid(ice_fields(st_mean).float()),
                                                    target_t=c.to_grid(ice_fields(truth_ice[:, :18]).float()),
                                                    mask=mask, area=area, n_members=n_members)
            bias_term = 0.0
            if with_grad and CHECKER_WEIGHT > 0:
                chk = checker_loss(day_z, wet)
                CHECKER_LOG.append(chk.detach())
                bias_term = bias_term + CHECKER_WEIGHT * chk
            if with_grad:       # the bias loss: the global batch's mean error per cell and variable
                err = torch.cat([c.at_ocean(day_z - truth).float(),
                                 ((st_mean - truth_ice[:, :18]) / joint.ice.state_std[None, :, None]).float()], 1)
                local = err.sum(0)                                                    # (24, N)
                with torch.no_grad():
                    total = torch.cat([local.detach().flatten(), local.new_tensor([float(len(err))])])
                    if world > 1:
                        dist.all_reduce(total)
                    n = total[-1]
                    m = total[:-1].view_as(local) / n
                part = (2.0 * m * local / n * w_cell).sum(-1)                         # (24,) d(m^2) = 2 m dm
                value = (m * m * w_cell).sum(-1)
                bias_term = bias_term + world * BIAS_WEIGHT * (part[:6].mean() + T.ICE_WEIGHT * part[6:].mean())
                biases.append(BIAS_WEIGHT * (value[:6].mean() + T.ICE_WEIGHT * value[6:].mean()))
        every.append(torch.stack([ocean_loss.detach(), ice_loss.detach()]))
        if with_grad:
            day_loss = (ocean_loss + T.ICE_WEIGHT * ice_loss + bias_term) / len(grad_days)
            if backward is not None:
                backward(day_loss)
            grad_loss = grad_loss + day_loss.detach()
            # the day's graph is gone: what carries on is detached at the next gradient day anyway
            memory = memory.detach()
            ice_prev, ice_cur, frazil, parts = (x.detach() for x in (ice_prev, ice_cur, frazil, parts))
    bias = torch.stack(biases).mean() if biases else torch.tensor(float("nan"))
    return grad_loss, torch.stack(every), bias
