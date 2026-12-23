"""Open water only (aice < 1e-3 over the period): MOM's tau against the bulk stress (put through t->u->t as in
stress_test.py), for variants: the record of step k (merge.py), of k-1, of k+1; no ocean current; regression slope and
correlation."""
exec(open("stress_test.py").read().split("a = ice[\"area\"].double()\nfor k in")[0])
a = ice["area"].double()
sel = (aice < 1e-3).all(0)
def bulk_for(rec, cur=True):
    tas, huss, uas, vas, psl = rec[:, 0] + 273.15, rec[:, 1] / 1000, rec[:, 2], rec[:, 3], rec[:, 4] / 0.01 + 101325
    u, v = (uo, vo) if cur else (0 * uo, 0 * vo)
    return open_ocean_fluxes(tas[:, None], huss[:, None], uas[:, None], vas[:, None], psl[:, None],
                             (sst + 273.15)[:, None], u[:, None], v[:, None])[:, :, 0]
Kt = torch.as_tensor(K)
variants = {"record k": bulk_for(atm[Kt // 2].double()), "record k-1": bulk_for(atm[(Kt - 1) // 2].double()),
            "record k+1": bulk_for(atm[(Kt + 1) // 2].double()), "no current": bulk_for(atm[Kt // 2].double(), False)}
for c, k in ((2, "taux"), (3, "tauy")):
    m = mom[k][:, sel]
    for name, b in variants.items():
        p = smooth(b[:, c])[:, sel]
        w = a[sel][None].expand_as(m)
        rms = lambda x: (x.pow(2) * w).sum().div(w.sum()).sqrt().item()
        slope = ((m * p * w).sum() / (p * p * w).sum()).item()
        corr = ((m * p * w).sum() / ((m * m * w).sum() * (p * p * w).sum()).sqrt()).item()
        print(f"{k} {name:10s}: resid {rms(m - p) / rms(m):.1%}, slope MOM/bulk {slope:.3f}, corr {corr:.4f}", flush=True)
