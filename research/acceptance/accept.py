"""Acceptance criteria for a free-run ensemble against ACCESS-OM2 (the user's question: when is it good enough?).
The emulator need not be closer to the real ocean than ACCESS-OM2; its departures from ACCESS-OM2 should be small
next to ACCESS-OM2's own interannual variability, and it should never blow up.

    C1 stability        no member goes astray
    C2 regional drift   per region and field (heat content, SST, SSS): |ensemble mean - ACCESS-OM2| of the annual
                        means, averaged over the last 5 years, below ACCESS-OM2's interannual std there (the std of
                        its detrended annual means)
    C3 local bias       the 25-year mean bias at each cell below ACCESS-OM2's interannual std of monthly anomalies
                        there, on at least 90% of the ocean area (SST, SSS, heat content)
    C4 variability      median ratio of interannual SST std, emulator / ACCESS-OM2, within 0.67-1.5

    python accept.py RUN_DIR           (RUN_DIR: member_*.pt and accessom2.pt; numbers to RUN_DIR/acceptance.csv)
"""
import csv
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/paper")
from figures import Run, anomalies, FIELDS                   # noqa: E402

REGIONS = {      # name: (lat_min, lat_max, lon_min, lon_max), degrees east 0-360
    "global": (-90, 90, 0, 360),
    "Arctic >66N": (66, 90, 0, 360),
    "Nordic/Barents 66-80N 30W-60E": None,               # crosses 0E (below)
    "N 30-66N": (30, 66, 0, 360),
    "N subtropics 10-30N": (10, 30, 0, 360),
    "tropics 10S-10N": (-10, 10, 0, 360),
    "S subtropics 40-10S": (-40, -10, 0, 360),
    "Southern Ocean <40S": (-90, -40, 0, 360),
}
LAST_YEARS, LOCAL_AREA, STD_RATIO = 5, 0.90, (0.67, 1.5)


def region_mask(run, name, box):
    if box is None:
        return (run.lat >= 66) & (run.lat <= 80) & ((run.lon >= 330) | (run.lon <= 60))
    return run.region(box)


def annual(x):
    """(..., months) -> (..., years) annual means (whole years only)."""
    n = x.shape[-1] // 12 * 12
    return x[..., :n].reshape(*x.shape[:-1], n // 12, 12).mean(-1)


def main(run_dir):
    run = Run(run_dir)
    rows, verdicts = [], {}
    w_all = run.area / run.area.sum()
    print(f"{run_dir}: {run.n_members} members, {run.n_astray} astray, {run.monthly.shape[1]} months; network {run.network}")
    verdicts["C1 stability"] = run.n_astray == 0
    rows.append(("C1", "members_astray", run.n_astray, 0, run.n_astray == 0))

    print("\nC2 regional drift: |bias| of annual means, last 5 years / ACCESS-OM2 interannual std (pass < 1)")
    ok2 = True
    em_mean = run.monthly.mean(0)                                               # (months, 8, N)
    for name, box in REGIONS.items():
        r = region_mask(run, name, box)
        w = run.area[r] / run.area[r].sum()
        line = []
        for f, (fname, units) in FIELDS.items():
            em = annual((em_mean[:, f][:, r] * w).sum(-1))
            om = annual((run.truth_monthly[:, f][:, r] * w).sum(-1))
            t = np.arange(len(om))
            sigma = (om - np.polyval(np.polyfit(t, om, 1), t)).std(ddof=1)
            bias = float(np.abs((em - om)[-LAST_YEARS:].mean()))
            ratio = bias / sigma
            ok2 &= ratio < 1
            rows.append(("C2", f"{name}: {fname}", ratio, 1, ratio < 1))
            line.append(f"{fname} {ratio:5.2f}{'' if ratio < 1 else ' FAIL'} (bias {bias:.3g}, std {sigma:.3g} {units})")
        print(f"  {name:32s} " + " | ".join(line))
    verdicts["C2 regional drift"] = ok2

    print(f"\nC3 local bias: area fraction where |25-year mean bias| < ACCESS-OM2's interannual std (pass >= {LOCAL_AREA:.0%})")
    ok3 = True
    for f, (fname, units) in FIELDS.items():
        bias = em_mean[:, f].mean(0) - run.truth_monthly[:, f].mean(0)
        sigma = anomalies(run.truth_monthly[:, f], axis=0).std(0)
        frac = float((w_all * (np.abs(bias) < sigma)).sum())
        ok3 &= frac >= LOCAL_AREA
        rows.append(("C3", f"{fname} area fraction", frac, LOCAL_AREA, frac >= LOCAL_AREA))
        print(f"  {fname:14s} {frac:6.1%}{'' if frac >= LOCAL_AREA else '  FAIL'}  (area-mean |bias| / std {float((w_all * np.abs(bias) / np.maximum(sigma, 1e-9)).sum()):.2f})")
    verdicts["C3 local bias"] = ok3

    a_em = anomalies(run.monthly[:, :, 2], axis=1)
    a_om = anomalies(run.truth_monthly[:, 2], axis=0)
    ratio = float(np.median(a_em.std(1).mean(0) / np.maximum(a_om.std(0), 1e-3)))
    ok4 = STD_RATIO[0] <= ratio <= STD_RATIO[1]
    rows.append(("C4", "median interannual SST std ratio", ratio, "0.67-1.5", ok4))
    verdicts["C4 variability"] = ok4
    print(f"\nC4 variability: median interannual SST std ratio {ratio:.2f} (pass 0.67-1.5){'' if ok4 else '  FAIL'}")

    print("\nVERDICT: " + "  ".join(f"{k}: {'pass' if v else 'FAIL'}" for k, v in verdicts.items()))
    with open(Path(run_dir) / "acceptance.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([("criterion", "quantity", "value", "threshold", "pass")] + rows)


if __name__ == "__main__":
    main(sys.argv[1])
