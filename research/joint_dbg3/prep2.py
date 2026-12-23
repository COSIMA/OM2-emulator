"""
joint_YYYY.pt -> joint2_YYYY.pt: the replayed remainder with CICE's timing for the open-water bulk formulae and MOM's
grid round trip for the stress (research/coupling/stress_test*.py, January 1970, open water):

  MOM's flux in step s is what CICE computed in its step s-1: on JRA55-do's record of step s-1 and on the ocean MOM
  sent at the end of step s-2 (CICE's from_ocean at record k is MOM's state at the end of k-1). With step s's record
  (native.ingest_year, prep.py) the bulk stress misses MOM's by 25-31% rms; with step s-1's, 12% (slope 1.000,
  correlation 0.993). The open-water radiation and precipitation already use step s-1's record (prep.py).
  The stress MOM's data holds went t -> u (MOM) -> t (our ingests): the merged stress goes through the same
  (stress_grid.tut): 15% -> 12%.

    rest_noice2 = rest_noice + B_now - B_cice                      heat, freshwater (B: the bulk formulae x (1 - a))
    rest_noice2 = rest_noice + B_now - a strocn - TUT(B_cice - a strocn)   stress
    salt unchanged
B_now: step s's record on the state at the end of s-1 (what prep.py took out); B_cice: step s-1's record on the
state at the end of s-2. a: MOM's ice fraction of step s; strocn: CICE's of step s-1.

    python prep2.py YEAR
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat, native_pool as npl      # noqa: E402
import stress_grid                                             # noqa: E402

ROOT = Path("/scratch/pawsey0364/txs156/OM2-emulator")
ICE = ROOT / "ice"


def bulk(grid, steps, state, aice):
    """the bulk formulae x (1 - aice) on JRA55-do's record of global steps `steps` and the surface of `state`
    (n, 6, N) physical"""
    records = nat.step_records(grid.weather, grid.month_starts, steps)
    surface = state[:, nat.SURFACE_FOR_COUPLER].float()
    return nat.native_open_ocean_fluxes(records, 1.0 - aice.float(),
                                        torch.stack([surface[:, 0] + 273.15, surface[:, 1], surface[:, 2]], 1)).double()


def main(year):
    t0 = time.time()
    grid = nat.Grid(npl.MONTHLY_PATH, npl.WEATHER_PATH, npl.RESTORE_TARGET_PATH)
    m = stress_grid.tut(grid.ocean_cells, grid.mask)
    oc = torch.load(ROOT / "native" / f"year_{year}.pt", weights_only=False, mmap=True)
    j = torch.load(ICE / f"joint_{year}.pt", weights_only=False, mmap=True)
    ice = torch.load(ICE / f"ice_year_{year}.pt", weights_only=False)          # whole: its arrays are cell-major
    stress = ice["to_ocean"][:, 4:6].contiguous()                                 # CICE's strocnx, strocny of each step
    del ice
    prv = ROOT / "native" / f"year_{year - 1}.pt"
    before2 = torch.load(prv, weights_only=False, mmap=True)["state"][-2] if prv.exists() else oc["start"]
    pice = ICE / f"ice_year_{year - 1}.pt"
    stress_prev = torch.load(pice, weights_only=False)["to_ocean"][-1, 4:6].clone() if pice.exists() else stress[0]
    state, start, first = oc["state"], oc["start"], int(oc["first_step"])
    S = state.shape[0]
    rest = j["rest_noice"].clone()
    check = []
    for k0 in range(0, S, 256):
        k1 = min(k0 + 256, S)
        s = torch.arange(k0, k1)
        a = oc["aice"][k0:k1].double()
        end1 = torch.cat([start[None], state[k0:k1 - 1]]) if k0 == 0 else state[k0 - 1:k1 - 1]    # end of s-1
        if k0 == 0:
            end2 = torch.cat([before2[None], start[None], state[:k1 - 2]])                         # end of s-2
        else:
            end2 = state[k0 - 2:k1 - 2]
        b_now = bulk(grid, s + first, end1, a)
        b_cice = bulk(grid, s - 1 + first, end2, a)
        st = torch.cat([stress_prev[None], stress[:k1 - 1]])[k0:] if k0 == 0 else stress[k0 - 1:k1 - 1]
        ice_tau = -a[:, None] * st.double()                                                        # -a strocn of s-1
        # the bulk formulae prep.py took out must be exactly what native.ingest_year took out of MOM's flux
        if k0 == 0:
            check.append((oc["rest"][k0:k1, :4].double() + b_now - oc["coupled"][k0:k1, :4].double()).abs().max().item())
        r = rest[k0:k1].double()
        r[:, :2] += b_now[:, :2] - b_cice[:, :2]
        merged = b_cice[:, 2:4] + ice_tau
        r[:, 2:4] += b_now[:, 2:4] + ice_tau - stress_grid.apply(m, merged.transpose(0, 1)).transpose(0, 1).double()
        rest[k0:k1] = r.float()
    out = {k: v for k, v in j.items()}
    out["rest_noice"] = rest.contiguous()
    a_ = torch.as_tensor(grid.area).double()
    applied = oc["coupled"]
    for c, name in enumerate(["heat", "freshwater", "tau_x", "tau_y", "salt"]):
        rms = lambda x: ((x.double() ** 2 * a_).sum(-1) / a_.sum()).mean().sqrt().item()
        f = applied[::97, c]
        print(f"{year} {name}: replayed / applied (area-weighted rms) {rms(j['rest_noice'][::97, c]) / rms(f):.1%} -> "
              f"{rms(rest[::97, c]) / rms(f):.1%}", flush=True)
    print(f"{year}: ingest's bulk reproduced to {max(check):.2e}", flush=True)
    torch.save(out, ICE / f"joint2_{year}.pt.tmp")
    (ICE / f"joint2_{year}.pt.tmp").rename(ICE / f"joint2_{year}.pt")
    print(f"{year}: written in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
