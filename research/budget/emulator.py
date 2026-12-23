"""A one-member free run (native_freerun.run) recording the step's column budget: per step, member 0, each term of
common.TERMS; summed over the region per day, and per cell per year. Also the region's daily SST, SSS, sea ice.
    python emulator.py NETWORK OUT FIRST_YEAR LAST_YEAR     -> OUT/budget.pt"""
import sys
from pathlib import Path
import torch
import common
from common import nat, pool
from Experiment import native_freerun as fr

network, out, first_year, last_year = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
fr.MEMBERS_PER_GPU = 1
rec = {}


def setup(step):
    c = step.coupler
    depth = step.limit_depth.cpu().numpy()
    sel, lat, lon = common.region(c.ocean_index.cpu().numpy(), depth)
    rec.update(sel=sel.to(c.mask.device), lat=lat, lon=lon, depth=depth, area=c.cell_area.double(), day0=None,
               daily={k: [] for k in common.TERMS + ["sst", "sss", "aice", "heat", "salt"]}, cur=None, yearly=[], year=None)


_coupler_forward = nat.NativeCoupler.forward
def coupler_forward(self, latest_z, inputs):
    rec["rest_flux"] = inputs["rest"]
    return _coupler_forward(self, latest_z, inputs)
nat.NativeCoupler.forward = coupler_forward

_limit = nat.FaceTransport.limit
def limit(self, out_east, out_north, out_fold, room_up, room_down):
    result = _limit(self, out_east, out_north, out_fold, room_up, room_down)
    rec["raw"] = self.converge(out_east, out_north, out_fold)
    rec["lim"] = self.converge(*result[:3])
    return result
nat.FaceTransport.limit = limit

_forward = nat.NativeStep.forward
def forward(self, prior, forcing_z, steps, fluxes, aice):
    out = _forward(self, prior, forcing_z, steps, fluxes, aice)
    with torch.no_grad():
        if "sel" not in rec:
            setup(self)
        c, area = self.coupler, rec["area"]
        F = fluxes[:1, nat.COLUMN_FLUXES].double()
        Fr = rec["rest_flux"][:1, nat.COLUMN_FLUXES].double()
        terms = {"surface_rest": nat.STEP_SECONDS * Fr, "surface_bulk": nat.STEP_SECONDS * (F - Fr),
                 "prescribed": common.prescribed(c.normalisation, steps[:1], F, self.mouth, self.area_weight),
                 "transport": c.at_ocean(rec["lim"][:1]) / area, "transport_unlimited": c.at_ocean(rec["raw"][:1]) / area}
        mean, std = c.normalisation.state(steps[:1])
        state = c.at_ocean(out[:1].float()).double() * std + mean                           # (1, 6, N) after the step
        s = int(steps[0]); day = s // nat.STEPS_PER_DAY; year = int(str(fr.day_month(day))[:4])
        if rec["year"] != year:
            rec["year"] = year
            rec["yearly"].append((year, {k: torch.zeros(2, len(area), dtype=torch.float64, device=area.device) for k in common.TERMS}))
        for k, v in terms.items():
            rec["yearly"][-1][1][k] += v[0]
        if rec["cur"] is None or rec["cur"][0] != day:
            if rec["cur"] is not None:
                close_day()
            rec["cur"] = (day, {k: 0.0 for k in rec["daily"]}, 0)
        d, acc, n = rec["cur"]
        sel = rec["sel"]
        for k, v in terms.items():
            acc[k] = acc[k] + (v[0][:, sel] * area[sel]).sum(-1)                           # J, kg over the region
        w = area[sel] / area[sel].sum()
        acc["sst"] = acc["sst"] + (state[0, 2, sel] * w).sum(); acc["sss"] = acc["sss"] + (state[0, 3, sel] * w).sum()
        acc["aice"] = acc["aice"] + (aice[0].double().reshape(-1)[-len(area):][sel] * w).sum()   # (N,) at ocean cells
        acc["heat"] = acc["heat"] + (state[0, 0, sel] * area[sel]).sum(); acc["salt"] = acc["salt"] + (state[0, 1, sel] * area[sel]).sum()
        rec["cur"] = (d, acc, n + 1)
    return out
nat.NativeStep.forward = forward


def close_day():
    d, acc, n = rec["cur"]
    if rec["day0"] is None:
        rec["day0"] = d
    for k in rec["daily"]:
        v = acc[k]
        if k in ("sst", "sss", "aice", "heat", "salt"):
            v = v / max(n, 1)
        rec["daily"][k].append(torch.as_tensor(v).double().cpu())


fr.run(network, out, first_year, last_year)
close_day()
torch.save({"day0": rec["day0"], "daily": {k: torch.stack(v) for k, v in rec["daily"].items()},
            "yearly": [(y, {k: v.cpu().float() for k, v in t.items()}) for y, t in rec["yearly"]],
            "region": rec["sel"].cpu(), "lat": rec["lat"], "lon": rec["lon"], "depth": rec["depth"], "terms": common.TERMS},
           out / "budget.pt")
print("budget saved", flush=True)
