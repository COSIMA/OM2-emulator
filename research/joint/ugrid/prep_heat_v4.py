"""v4's residual heat (2026-12-16, research/joint/exact/heat_merge.py): two heat terms move from the prescribed residual
into the joint step, computed there from the emulator's own ice and state:
  (a) the latent heat of the snowfall melting in open water, MOM's fprec_melt_heat = -Lf (1 - a) prsn (CICE's merge
      leaves it out; prsn from step s-1's JRA55-do record, CICE's timing): 3% of the heat poleward of 55 deg -> 0.2%
  (b) the heat of the freshwater flux, MOM's sfc_hflux_pme = cp0 pme_net SST (0 C reference; river heat separate)
so  rest_heat = rest_noice heat + Lf (1 - a_ACCESS) prsn_prev - sfc_hflux_pme (MOM's own, per step), and
    nonpme    = pme_river - pme_net (MOM's), the part of the emulator's freshwater flux whose heat is not in pme
(the step forms pme_net = fw - nonpme from its own freshwater flux fw).
-> native/ugrid/rest_heat_v4_YYYY.pt {"rest_heat" (S, N), "nonpme" (S, N)}
Self-check on ACCESS-OM2's state: rest_heat - Lf (1-a) prsn_prev + cp0 SST (pme_river - nonpme) vs rest_noice heat.
    python prep_heat_v4.py YEAR"""
import sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat

ROOT = Path("/scratch/pawsey0364/txs156/OM2-emulator"); ICE = ROOT / "ice"
LF, CP0 = 3.337e5, 3992.10322329649


def main(year):
    out_path = ROOT / "native" / "ugrid" / f"rest_heat_v4_{year}.pt"
    if out_path.exists():
        print("done already"); return
    t0 = time.time()
    oc = torch.load(ROOT / "native" / f"year_{year}.pt", weights_only=False, mmap=True)
    rest = torch.load(ICE / f"joint3_{year}.pt", weights_only=False, mmap=True)["rest_noice"]
    atm = torch.load(ICE / f"atm_{year}.pt", weights_only=False, mmap=True)["records"]
    pa = ICE / f"atm_{year - 1}.pt"
    before = torch.load(pa, weights_only=False, mmap=True)["records"][-1] if pa.exists() else atm[0]
    S = oc["state"].shape[0]
    prv = ROOT / "native" / f"year_{year - 1}.pt"
    sst_before = torch.load(prv, weights_only=False, mmap=True)["state"][-1, 2] if prv.exists() else oc["start"][2]
    nat.RERUN_NAMES["pme_net"] = ("pme_net", nat.STEP_VALUE, False)
    folders = [nat.RERUN / str(year)] + ([nat.RERUN / str(year + 1)] if (nat.RERUN / str(year + 1)).exists() else [])
    rerun = nat.RerunYear(year, folders)
    grid_cells = np.flatnonzero(np.load(ROOT / "research" / "joint" / "vbound" / "tmask.npy").ravel())
    rh = torch.empty(S, rest.shape[-1]); nonpme = torch.empty(S, rest.shape[-1])
    worst, scale, err_prev, err_now, pme2 = 0.0, 0.0, 0.0, 0.0, 0.0
    for k0 in range(0, S, 256):
        k1 = min(k0 + 256, S)
        s = torch.arange(k0, k1)
        rd = lambda key: torch.from_numpy(np.nan_to_num(rerun.read(key, list(range(k0, k1))).reshape(k1 - k0, -1)[:, grid_cells])).double()
        pme_h, pme_net, pme_river = rd("sfc_hflux_pme"), rd("pme_net"), rd("pme_river")
        a = oc["aice"][k0:k1].double()
        ridx = (s - 1) // 2                                                   # step s-1's record
        prsn = torch.where((ridx >= 0)[:, None], atm[ridx.clamp(min=0), 8].double(), before[8].double()[None]) / 86400.0
        old = rest[k0:k1, 0].double()
        new = old + LF * (1 - a) * prsn - pme_h
        rh[k0:k1] = new.float(); nonpme[k0:k1] = (pme_river - pme_net).float()
        # self-check: on ACCESS-OM2's state the step's added-back terms rebuild the old residual
        sst_prev = torch.cat([sst_before[None], oc["state"][:k1 - 1, 2]])[k0:] if k0 == 0 else oc["state"][k0 - 1:k1 - 1, 2]
        sst_prev, sst_now = sst_prev.double(), oc["state"][k0:k1, 2].double()
        fw = oc["coupled"][k0:k1, 1].double()                                 # MOM's freshwater flux (pme_river)
        back_prev = new - LF * (1 - a) * prsn + CP0 * sst_prev * (fw - (pme_river - pme_net))
        back_now = new - LF * (1 - a) * prsn + CP0 * sst_now * (fw - (pme_river - pme_net))
        err_prev += (back_prev - old).pow(2).sum().item(); err_now += (back_now - old).pow(2).sum().item()
        pme2 += pme_h.pow(2).sum().item(); scale += old.pow(2).sum().item()
        worst = max(worst, (fw - pme_river).abs().max().item())
    torch.save({"rest_heat": rh, "nonpme": nonpme}, str(out_path) + ".tmp")
    Path(str(out_path) + ".tmp").rename(out_path)
    print(f"{year}: {S} steps; MOM fw vs pme_river max |diff| {worst:.2e}; rebuild error rms / pme rms: SST end s-1 "
          f"{(err_prev / pme2) ** 0.5:.3e}, end s {(err_now / pme2) ** 0.5:.3e}; / heat-residual rms: "
          f"{(err_prev / scale) ** 0.5:.3e}, {(err_now / scale) ** 0.5:.3e}; {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
