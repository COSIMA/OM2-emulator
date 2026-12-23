"""
Joint MOM5+CICE emulator: per-year inputs and targets -> ice/joint_YYYY.pt.

The ocean's coupled flux of step s, as CICE merges it (cpl_forcing_handler.F90 get_i2o_fluxes; research/coupling/
merge.py: heat 1 %, salt and aice exact on ACCESS-OM2's own state), split into what the emulators make and the rest:
    heat  = rest_noice + (1 - a) (B_heat(SST) + rlds + rsds (1 - alb)) + fhocn + fswthru + frazil
    fw    = rest_noice + (1 - a) (B_fw(SST) + prra + prsn)            + fresh
    tau   = rest_noice + (1 - a)  B_tau                               - a strocn
    salt  = rest_noice + R(SSS)                                       + 1000 fsalt
a: the ice fraction of step s (CICE's at the end of s-1), the ice terms CICE's of step s-1 (MOM gets them a step
late), frazil MOM's own of step s (CICE's frzmlt of s+1, which equals it: research/coupling/frzmlt.py),
alb = 0.069 - 0.011 cos(2 lat) (input_ice.nml cst_ocn_albedo false); the radiation and precipitation CICE's of
s-1 too, from s-1's JRA55-do record (the bulk B stays native.ingest_year's: step s's record on the state at the end
of s-1). The native ingest's `rest` already has the bulk
B and the restoring R on ACCESS-OM2's state taken out (native.ingest_year), so
    rest_noice = rest - (1 - a)(radiation, precipitation) - ice terms - frazil
and on ACCESS-OM2's own state and ice the joint flux is exactly the flux MOM applied.

    joint_YYYY.pt:  rest_noice (S, 5, N) float32   FLUXES order: heat, freshwater, tau_x, tau_y, salt
                    ice_daily  (days, 28, N) float32  ice state (18) and to-ocean fluxes (6) daily means; the day's
                                                      dvidtt, dvidtd, daidtt, daidtd sums (4)
                    ice_last2  (days, 36, N) float32  the ice state at the end of each day's last two steps
                    frazil_last (days, N) float32     MOM's frazil heat of each day's last step (the ice's freeze
                                                      potential at the next day's first step)
                    ice_parts_last (days, 6, N)       CICE's to-ocean fluxes of each day's last step (the ocean's at
                                                      the next day's first step)
    python prep.py YEAR
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/scratch/pawsey0364/txs156/OM2-emulator")
ICE = ROOT / "ice"
SPD = 16


def lat_of(cells):
    import xarray as xr
    m = xr.open_dataset(ROOT / "data" / "1deg_ocean_heat_emulator_data_v5.nc")
    return torch.from_numpy(np.broadcast_to(m["yt_ocean"].values[:, None], (300, 360)).ravel()[cells].astype(np.float64))


def main(year):
    # read whole, sequentially: memory-mapped, the scattered reads of these ~110 GB left the job in disk-wait for hours
    oc = torch.load(ROOT / "native" / f"year_{year}.pt", weights_only=False)
    ice = torch.load(ICE / f"ice_year_{year}.pt", weights_only=False)
    atm = torch.load(ICE / f"atm_{year}.pt", weights_only=False)["records"]
    pa = ICE / f"atm_{year - 1}.pt"
    atm_prev = torch.load(pa, weights_only=False, mmap=True)["records"] if pa.exists() else None
    nxt = ICE / f"ice_year_{year + 1}.pt"
    ice_next = torch.load(nxt, weights_only=False, mmap=True) if nxt.exists() else None
    prv = ICE / f"ice_year_{year - 1}.pt"
    ice_prev = torch.load(prv, weights_only=False, mmap=True) if prv.exists() else None
    S = oc["rest"].shape[0]
    assert ice["state"].shape[0] >= S, (ice["state"].shape, S)
    N = oc["rest"].shape[-1]
    alb = (0.069 - 0.011 * torch.cos(2 * torch.deg2rad(lat_of(ice["cells"].numpy())))).float()
    to_ocean = ice["to_ocean"]                     # fresh, fsalt, fhocn, fswthru, strocnx, strocny (kg/m2/s, W/m2, N/m2)
    frz = ice["from_ocean"][:, 4]                  # CICE's frzmlt; its positive part at s+1 = MOM's frazil of s
    rest_noice = torch.empty(S, 5, N)
    chunk = 512
    for k0 in range(0, S, chunk):
        k1 = min(k0 + chunk, S)
        s = torch.arange(k0, k1)
        a = oc["aice"][k0:k1].float()                                              # MOM's ice fraction of s
        # the open-water radiation and precipitation MOM gets at s: CICE's of s-1, from s-1's JRA55-do record
        prev = (s - 1) // 2
        rec = torch.cat([(atm_prev[-1:] if atm_prev is not None else atm[0:1]).float(), atm[prev[1:]].float()]) \
            if k0 == 0 else atm[prev].float()
        rad = rec[:, 6] + rec[:, 5] * (1 - alb)                                    # rlds + rsds (1 - alb)
        pre = (rec[:, 7] + rec[:, 8]) / 86400.0                                    # kg/m2/s
        # the ice terms of step s-1
        if k0 == 0:
            first = (ice_prev["to_ocean"][-1:] if ice_prev is not None else to_ocean[0:1]).float()
            parts = torch.cat([first, to_ocean[k0:k1 - 1].float()])
        else:
            parts = to_ocean[k0 - 1:k1 - 1].float()
        # MOM's frazil of step s: CICE's frzmlt of s+1, positive part
        if k1 + 1 <= frz.shape[0]:
            fz = frz[k0 + 1:k1 + 1].float()
        else:
            tail = ice_next["from_ocean"][0:1, 4].float() if ice_next is not None else frz[-1:].float()
            fz = torch.cat([frz[k0 + 1:].float(), tail])[:k1 - k0]
        frazil = fz.clamp(min=0)
        r = oc["rest"][k0:k1].float().clone()
        r[:, 0] -= (1 - a) * rad + parts[:, 2] + parts[:, 3] + frazil
        r[:, 1] -= (1 - a) * pre + parts[:, 0]
        r[:, 2] -= -a * parts[:, 4]
        r[:, 3] -= -a * parts[:, 5]
        r[:, 4] -= 1000.0 * parts[:, 1]
        rest_noice[k0:k1] = r
    days = S // SPD
    st = ice["state"][:S].view(days, SPD, 18, N)
    daily = torch.cat([st.float().mean(1), to_ocean[:S].view(days, SPD, 6, N).float().mean(1),
                       ice["tend"][:S].view(days, SPD, 4, N).float().sum(1)], 1)
    last2 = st[:, -2:].reshape(days, 36, N).float()
    frazil_last = frz[SPD:S + 1:SPD].float().clamp(min=0)                         # frzmlt of each next day's first step
    if frazil_last.shape[0] < days:
        tail = ice_next["from_ocean"][0:1, 4].float().clamp(min=0) if ice_next is not None else frazil_last[-1:]
        frazil_last = torch.cat([frazil_last, tail])
    parts_last = to_ocean[SPD - 1:S:SPD].float()
    out = {"rest_noice": rest_noice, "ice_daily": daily, "ice_last2": last2, "frazil_last": frazil_last,
           "ice_parts_last": parts_last, "first_step": oc["first_step"]}
    # own, day-major storage: views of the ingest's cell-major arrays would save whole and read scattered
    out = {k: (v.contiguous().clone() if torch.is_tensor(v) else v) for k, v in out.items()}
    for k, v in out.items():
        if torch.is_tensor(v) and v.is_floating_point() and not torch.isfinite(v).all():
            raise ValueError(f"{year} {k}: non-finite")
    # what the split left in the rest: the ocean-mean and rms of each flux before and after
    a_ = ice["area"].double()
    for c, name in enumerate(["heat", "freshwater", "tau_x", "tau_y", "salt"]):
        before, after = oc["rest"][::97, c].double(), rest_noice[::97, c].double()
        rms = lambda x: ((x ** 2 * a_).sum(-1) / a_.sum()).mean().sqrt().item()
        print(f"{year} {name}: rms rest {rms(before):.4g} -> rest_noice {rms(after):.4g}", flush=True)
    torch.save(out, ICE / f"joint_{year}.pt.tmp")
    (ICE / f"joint_{year}.pt.tmp").rename(ICE / f"joint_{year}.pt")
    print(f"{year}: written", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
