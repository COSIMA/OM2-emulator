"""v11 prototype, step 1 (2026-12-19): would ACCESS-OM2 itself obey the stability rule v11 imposes?
v11 moves heat and salt only by non-negative water exchanges between neighbouring columns (CFL-capped), so after the
surface terms are taken out each column's new mean temperature / salinity is a weighted average of its own and its
neighbours' old values (a discrete maximum principle). Here, from ACCESS-OM2's own 1.5-h snapshots and fluxes:
  1. closure: the column change against the divergence of its saved face fluxes (all processes) + surface terms
  2. the rule: is the lateral-only new column mean inside the old range over the cell and its neighbours?
     bound sets: A column means of the cell + 4 neighbours; B A plus their SSTs; C B over the 8 neighbours
     reported as the share of wet cells outside, and by how much, by depth class"""
import sys, numpy as np, netCDF4
R = "/scratch/pawsey0364/txs156/OM2-emulator/rerun_step/"; RHO0, CP = 1035.0, 3992.10322329649; DT = 5400.0
with netCDF4.Dataset(R + "output000/ocean/ocean_grid.nc") as g:
    ht = g["ht"][:].filled(0).astype(float); area = g["area_t"][:].filled(0).astype(float)
wet = ht > 0; wet[-1] = False                                    # the tripolar fold row left out
def f(ds, k, s): return ds[k][s].filled(0).astype(float)
def shifts(a, eight=False):
    out = [a, np.roll(a, 1, 1), np.roll(a, -1, 1), np.vstack([a[:1], a[:-1]]), np.vstack([a[1:], a[-1:]])]
    if eight: out += [np.roll(out[3], 1, 1), np.roll(out[3], -1, 1), np.roll(out[4], 1, 1), np.roll(out[4], -1, 1)]
    return out
def wetonly(vals, w): return [np.where(ww, v, np.nan) for v, ww in zip(vals, w)]
cls = [(0, 50), (50, 200), (200, 1e5)]
for run, mon, steps in (("output000", "1970_01", range(160, 192)), ("output002", "1970_07", range(160, 192))):
    S = netCDF4.Dataset(R + f"{run}/ocean/ocean_step_snap__{mon}.nc"); F = netCDF4.Dataset(R + f"{run}/ocean/ocean_step_flux__{mon}.nc")
    stat = {k: [] for k in ("T", "S")}; clo = {k: [] for k in ("T", "S")}
    for n in steps:
        o, w_ = n, n                                                  # flux record n covers snapshot n -> n+1 (proto_closure.py: heat closes to 0.00%, salt 0.8%)
        eta0, eta1 = f(S, "eta_t", o), f(S, "eta_t", o + 1); m0, m1 = RHO0 * (ht + eta0), RHO0 * (ht + eta1)
        pme = f(F, "pme_river", w_); dm_lat = (m1 - m0) - DT * pme
        sst0 = f(S, "surface_temp", o); sss0 = f(S, "surface_salt", o)
        for tr, sfc, conv, faces in (
            ("T", f(F, "net_sfc_heating", w_) + f(F, "frazil_3d_int_z", w_) + f(F, "temp_eta_smooth", w_), 1 / CP,
             [("temp_xflux_adv_int_z", "temp_yflux_adv_int_z"), ("temp_xflux_gm_int_z", "temp_yflux_gm_int_z"), ("temp_xflux_submeso_int_z", "temp_yflux_submeso_int_z"),
              ("temp_xflux_ndiffuse_int_z", "temp_yflux_ndiffuse_int_z"), ("temp_sigma_diff_xflux_int_z", "temp_sigma_diff_yflux_int_z")]),
            ("S", f(F, "sfc_salt_flux_coupler", w_) + f(F, "sfc_salt_flux_ice", w_) + f(F, "sfc_salt_flux_restore", w_) + f(F, "salt_eta_smooth", w_), 1000.0,
             [("salt_xflux_adv_int_z", "salt_yflux_adv_int_z"), ("salt_xflux_gm_int_z", "salt_yflux_gm_int_z"), ("salt_xflux_submeso_int_z", "salt_yflux_submeso_int_z"),
              ("salt_xflux_ndiffuse_int_z", "salt_yflux_ndiffuse_int_z"), ("salt_sigma_diff_xflux_int_z", "salt_sigma_diff_yflux_int_z")])):
            key = "temp_int_rhodz" if tr == "T" else "salt_int_rhodz"; H0, H1 = f(S, key, o), f(S, key, o + 1)
            dH_lat = (H1 - H0) - DT * sfc * conv                         # the column's change from lateral exchange only
            Fx = sum(f(F, a, w_) for a, _ in faces); Fy = sum(f(F, b, w_) for _, b in faces)
            div_in = (np.roll(Fx, 1, 1) - Fx + np.vstack([np.zeros_like(Fy[:1]), Fy[:-1]]) - Fy) / np.where(area > 0, area, 1) * DT * conv
            clo[tr].append((dH_lat[wet] - div_in[wet], dH_lat[wet]))
            mean0 = np.where(m0 > 0, H0 / np.where(m0 > 0, m0, 1), 0); lat = (H0 + dH_lat) / np.where(m0 + dm_lat > 0, m0 + dm_lat, 1)
            surf = sst0 if tr == "T" else sss0
            for name, sets in (("A", [shifts(mean0)]), ("B", [shifts(mean0), shifts(surf)]), ("C", [shifts(mean0, True), shifts(surf, True)])):
                w = shifts(wet, name == "C"); vals = sum((wetonly(s, w) for s in sets), [])
                lo, hi = np.nanmin(np.stack(vals), 0), np.nanmax(np.stack(vals), 0)
                out = np.maximum(lo - lat, lat - hi).clip(0)
                stat[tr].append((name, out[wet], ht[wet]))
    for tr in ("T", "S"):
        r = np.concatenate([a for a, _ in clo[tr]]); d = np.concatenate([b for _, b in clo[tr]])
        print(f"{mon} {tr} closure: lateral change RMS {np.sqrt((d ** 2).mean()):.4g}, residual after the face-flux divergence RMS {np.sqrt((r ** 2).mean()):.4g} ({np.sqrt((r ** 2).mean() / (d ** 2).mean()):.2%})", flush=True)
        for name in "ABC":
            o_ = np.concatenate([a for nm, a, _ in stat[tr] if nm == name]); h_ = np.concatenate([h for nm, _, h in stat[tr] if nm == name])
            row = f"{mon} {tr} rule {name}: outside {np.mean(o_ > 1e-9):.3%} of cell-steps"
            for lo_, hi_ in cls:
                c = (h_ > lo_) & (h_ <= hi_); oc = o_[c]
                row += f" | depth {lo_:g}-{hi_:g} m: {np.mean(oc > 1e-9):.2%}, by 99th pct {np.quantile(oc, .99):.3g}, max {oc.max():.3g}"
            print(row, flush=True)
