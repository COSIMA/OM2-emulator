"""v16d (2026-12-22): the surface current's balanced part, geostrophic from sea level plus Ekman from the surface stress (wind
over open water and the ice's stress, as MOM receives it): u_b + i v_b = a (u_g + i v_g) + c (tau_x + i tau_y) / (rho f), a and
c complex, by latitude band and calendar month (fitbal.py: ACCESS-OM2's daily currents; it explains 84-97% of their variance
poleward of 20 deg, ~50% in 5-20 deg). Faded out between 3 and 8 deg of the equator (f -> 0). The step adds the change of the
balanced part over the step to the current (fast.forward): the network's update acts on the rest, which it learns freely."""
import os
import numpy as np, torch, torch.nn as nn, netCDF4

GRID = os.path.join(os.environ.get("OM2_ROOT", "/scratch/pawsey0364/txs156/OM2-emulator"), "rerun_step/output000/ocean/ocean_grid.nc")
TABLE = os.path.join(os.environ.get("OM2_RESEARCH", os.path.join(os.environ.get("OM2_ROOT", "/scratch/pawsey0364/txs156/OM2-emulator"), "research")), "joint_v16d/balance_table.pt")
G, RHO = 9.8, 1035.0


class SurfaceBalance(nn.Module):
    def __init__(self, device):
        super().__init__()
        with netCDF4.Dataset(GRID) as g:
            F = lambda k: np.ma.filled(g[k][:], 0).astype(np.float64).squeeze()
            dxu, dyu, kmu, kmt, lat = F("dxu"), F("dyu"), F("kmu"), F("kmt"), F("geolat_c")
        E = lambda a: np.roll(a, -1, -1); N = lambda a: np.concatenate([a[1:], a[-1:]])
        wet = (kmu > 0) & (kmt > 0) & (E(kmt) > 0) & (N(kmt) > 0) & (N(E(kmt)) > 0); wet[-1] = False
        t = torch.load(TABLE, weights_only=False)
        edges = t["edges"].numpy(); mid = 0.5 * (edges[1:] + edges[:-1])
        fade = np.clip((np.abs(lat) - 3.0) / 5.0, 0, 1) * wet
        f = 2 * 7.2921e-5 * np.sin(np.deg2rad(lat)); f = np.where(np.abs(lat) >= 3, f, 1.0)
        maps = {}
        for name in ("a", "c"):
            x = t[name].numpy()                                             # (12, NB) complex
            re = np.zeros((12,) + lat.shape); im = np.zeros_like(re)
            for m in range(12):
                ok = np.isfinite(x[m])
                re[m] = np.interp(lat, mid[ok], x[m].real[ok]); im[m] = np.interp(lat, mid[ok], x[m].imag[ok])
            maps[name] = (re * fade, im * fade)
        T = lambda v: torch.tensor(v, dtype=torch.float64, device=device)
        for k, v in dict(a_re=maps["a"][0], a_im=maps["a"][1], c_re=maps["c"][0], c_im=maps["c"][1],
                         gf=G / f * wet, rf=1.0 / (RHO * f) * wet, idx=1.0 / np.maximum(dxu, 1.0), idy=1.0 / np.maximum(dyu, 1.0)).items():
            self.register_buffer(k, T(v), persistent=False)

    def forward(self, eta, tx, ty, month):
        """eta (B, H, W) m at the tracer cells; tx, ty (B, H, W) N/m2 at the corners; month (B,) 0-11 -> u_b, v_b (B, H, W) m/s"""
        E = lambda a: torch.roll(a, -1, -1)
        N = lambda a: torch.cat([a[:, 1:], a[:, -1:]], 1)
        dex = 0.5 * ((E(eta) - eta) + (N(E(eta)) - N(eta))) * self.idx          # d eta / dx at the corner (B grid)
        dey = 0.5 * ((N(eta) - eta) + (N(E(eta)) - E(eta))) * self.idy
        gu, gv = -self.gf * dey, self.gf * dex
        eu, ev = self.rf * tx, self.rf * ty
        ar, ai, cr, ci = self.a_re[month], self.a_im[month], self.c_re[month], self.c_im[month]
        return ar * gu - ai * gv + cr * eu - ci * ev, ar * gv + ai * gu + cr * ev + ci * eu
