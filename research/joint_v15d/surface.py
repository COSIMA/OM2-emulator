"""The heat budget of the ice's surface, as CICE's (2026-12-22): sunlight absorbed (ice_shortwave.F90, albedo_type 'default'),
longwave, sensible and latent heat (ice_atmo.F90, ice_therm_shared.F90) and the heat conducted through snow and ice set the
surface temperature of each thickness category, at most 0 C; at 0 C the heat left over melts snow, then ice
(ice_therm_vertical.F90). Settings from ACCESS-OM2's cice_in.nml. Unlike its 7 ice layers the conduction is the steady one
(ice_therm_0layer.F90): the emulator's state has no ice temperatures. Nothing here is fitted."""
import torch
RHOI, RHOS, LSUB, LVAP, CP_AIR, EPS, SIG, T0 = 917.0, 330.0, 2.835e6, 2.501e6, 1005.0, 0.95, 5.67e-8, 273.15
LF = LSUB - LVAP; KSNO, KICE, SNOWPATCH, ALBO, AHMAX = 0.31, 2.03, 0.02, 0.06, 0.1
VIS, NIR = 0.28 + 0.24, 0.31 + 0.17                                       # CICE's split of the sunlight
ALB = dict(icev=0.86, icei=0.44, snowv=0.98, snowi=0.70); DMLT, DMLTV, DMLTI, DT_MLT, I0VIS, KAPPAV = -0.02, -0.1, -0.15, 1.0, 0.70, 1.4
QI, TI, ZVIR, CPVIR, KARMAN, G, ZLVL = 11637800.0, 5897.8, 0.606, 1.81e3 / 1005.0 - 1.0, 0.4, 9.80665, 10.0
RDN = KARMAN / 9.903487552536127                                          # von Karman / ln(zref / iceruf), 10 m and 0.5 mm


def sunlight(hi, hs, ts, sw):
    """absorbed at the surface and in the ice (W/m2); what passes through to the ocean is left out"""
    fh = (torch.atan(4 * hi) / torch.atan(torch.tensor(4 * AHMAX, dtype=hi.dtype, device=hi.device))).clamp(max=1.0); ft = (-ts / DT_MLT - 1.0).clamp(max=0.0)
    iv = (ALB["icev"] * fh + ALBO * (1 - fh) - DMLT * ft).clamp_min(ALBO); ii = (ALB["icei"] * fh + ALBO * (1 - fh) - DMLT * ft).clamp_min(ALBO)
    sv, si = ALB["snowv"] - DMLTV * ft, ALB["snowi"] - DMLTI * ft; sn = hs / (hs + SNOWPATCH)
    absorbed = sw * (VIS * ((1 - iv) * (1 - sn) + (1 - sv) * sn) + NIR * ((1 - ii) * (1 - sn) + (1 - si) * sn))
    return absorbed - sw * VIS * (1 - iv) * (1 - sn) * I0VIS * torch.exp(-KAPPAV * hi)


def exchange(ts, ta, qa, rho, wind):
    """the transfer coefficients of sensible and latent heat (W/m2/K, W/m2 per kg/kg), 5 passes on the stability"""
    tk = ts + T0; ssq = QI * torch.exp(-TI / tk) / rho; dt, dq = ta - tk, qa - ssq; cp = CP_AIR * (1 + CPVIR * ssq); thva = ta * (1 + ZVIR * qa)
    us, tst, qst = RDN * wind, RDN * dt, RDN * dq
    for _ in range(5):
        hol = (KARMAN * G * ZLVL * (tst / thva + qst / (1 / ZVIR + qa)) / us ** 2).clamp(-10.0, 10.0)
        x = (1 - 16 * hol).abs().clamp_min(1.0) ** 0.25
        st = -(0.7 * hol + 0.75 * (hol - 14.3) * torch.exp(-0.35 * hol) + 10.7)
        pm = torch.where(hol >= 0, st, torch.log((1 + x * (2 + x)) * (1 + x * x) / 8) - 2 * torch.atan(x) + 0.5 * torch.pi)
        ph = torch.where(hol >= 0, st, 2 * torch.log((1 + x * x) / 2))
        rd, rh = RDN / (1 - RDN / KARMAN * pm), RDN / (1 - RDN / KARMAN * ph)
        us, tst, qst = rd * wind, rh * dt, rh * dq
    return rho * us * cp * rh + 1.0, rho * us * LSUB * rh


def budget(area, vice, vsno, tsfc, atm, uv_ice, sss, dt):
    """area, vice, vsno (B, 5, N); tsfc (B, N) the last surface temperature; atm (B, 9, N) as ice/atmos.py's, its wind along
    the grid; uv_ice (B, 2, N) -> the surface temperature of each category (B, 5, N) C, the snow and the ice melted at the
    top in the step (B, 5, N) m per unit cell area"""
    a = area.clamp_min(1e-6); on = area > 1e-6; thin = area < 1e-2      # hardly any ice: its thickness without gradient (1 / area)
    hi, hs = (vice / a).clamp_min(0.01), (vsno / a).clamp_min(0.0)
    hi, hs = torch.where(thin, hi.detach(), hi), torch.where(thin, hs.detach(), hs)
    e = lambda x: x[:, None]
    ta, qa, sw, lw = e(atm[:, 0] + T0), e(atm[:, 1] / 1000), e(atm[:, 5]), e(atm[:, 6]); rho = e(atm[:, 4] * 100 + 101325.0) / (287.04 * ta * (1 + ZVIR * qa))
    wind = e(torch.sqrt((atm[:, 2] - uv_ice[:, 0]) ** 2 + (atm[:, 3] - uv_ice[:, 1]) ** 2 + 1e-8)).clamp_min(0.5)
    k = 1.0 / (hi / KICE + hs / KSNO); tb = -0.054 * e(sss); ts = e(tsfc).clamp(-70.0, 0.0).expand_as(hi)
    for _ in range(2):
        cs, cl = exchange(ts, ta, qa, rho, wind); sun = sunlight(hi, hs, ts, sw)
        for _ in range(4):                                                  # Newton on the budget, the coefficients held
            tk = ts + T0; q = QI * torch.exp(-TI / tk) / rho
            f = sun + EPS * lw - EPS * SIG * tk ** 4 + cs * (ta - tk) + cl * (qa - q) + k * (tb - ts)
            ts = (ts + f / (4 * EPS * SIG * tk ** 3 + cs + cl * q * TI / tk ** 2 + k)).clamp(-80.0, 0.0)
    sun = sunlight(hi, hs, ts, sw); tk = ts + T0; q = QI * torch.exp(-TI / tk) / rho
    f = sun + EPS * lw - EPS * SIG * tk ** 4 + cs * (ta - tk) + cl * (qa - q) + k * (tb - ts)
    heat = torch.where((ts > -1e-3) & on, f.clamp_min(0.0), torch.zeros_like(f)) * dt * area                  # J/m2 of the cell
    snow = torch.minimum(heat / (RHOS * LF), vsno.clamp_min(0.0)); ice = torch.minimum((heat - snow * RHOS * LF) / (RHOI * LF), vice.clamp_min(0.0))
    return ts, snow, ice
