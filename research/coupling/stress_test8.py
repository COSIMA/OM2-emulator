"""MOM5 ocean_sbc.F90:3453: 'assume the u_flux and v_flux from coupler are on B-grid' -- CICE's t-cell stress (j, i)
goes to MOM's u-cell (j, i) unaveraged, times umask. stress_test4.py's comparison with that placement."""
exec(open("stress_test4.py").read().split("base = bulk(")[0])
tx, ty = bulk(*winds["float32 remap"], uo_u, vo_u)
for name, op in (("t -> u 4-cell mean (prep2 now)", lambda p: t_to_u(p)), ("same index (MOM5's rule)", lambda p: p)):
    out = []
    for k, p in (("tau_x", tx), ("tau_y", ty)):
        pu, m = op(p)[:, sel], mom[k][:, sel]
        ok = np.isfinite(pu) & np.isfinite(m)
        out.append(f"{k} {np.sqrt(((m - pu)[ok] ** 2).mean() / (m[ok] ** 2).mean()):.3%} (slope {(m[ok] * pu[ok]).sum() / (pu[ok] ** 2).sum():.5f}, max abs {np.abs(m - pu)[ok].max():.2e})")
    print(f"{name:32s} " + ", ".join(out), flush=True)
