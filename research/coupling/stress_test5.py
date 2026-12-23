"""stress_test4.py's comparison (ice-free tropics, MOM's u-cells), the winds (and tas, huss, psl held) in time:
held record k // 2 (now) against linear interpolation of the instantaneous 3-hourly winds to a time within CICE's
step k: its start (1.5 k h), middle, end."""
exec(open("stress_test4.py").read().split("base = bulk(")[0])
recs = np.unique(np.concatenate([K // 2, K // 2 + 1]))
raw2 = {}
for v in ("uas", "vas"):
    with nc.Dataset(f"{R}/data/jra_flux/{v}_input4MIPs_atmosphericState_OMIP_MRI-JRA55-do-1-4-0_gr_197001010000-197012312100.nc") as d:
        x = np.asarray(d[v][recs], np.float64).reshape(len(recs), -1)
    raw2[v] = (M @ x.T).T.reshape(len(recs), H, W)
def at(hours):                                   # linear in time between instantaneous records 3 h apart
    r0 = np.floor(hours / 3).astype(int); w1 = (hours / 3 - r0)[:, None, None]
    i0, i1 = np.searchsorted(recs, r0), np.searchsorted(recs, r0 + 1)
    return [(1 - w1) * raw2[v][i0] + w1 * raw2[v][i1] for v in ("uas", "vas")]
cur = currents["u_to_t"]
report("held record k // 2 (now)", *bulk(*winds["float32 remap"], *cur))
for name, h in (("interp. to step start", 1.5 * K), ("interp. to step middle", 1.5 * K + 0.75), ("interp. to step end", 1.5 * K + 1.5)):
    report(name, *bulk(*at(h.astype(float)), *cur))
