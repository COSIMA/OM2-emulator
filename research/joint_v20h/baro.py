"""v14 (2026-12-21): MOM5's barotropic step (ocean_barotropic.F90, pred_corr_tropic_depth_bgrid; this run's namelist): B grid,
80 substeps of 67.5 s in each 1.5 h step, predictor-corrector gamma 0.2, semi-implicit Coriolis, quadratic bottom drag held over
the step (as MOM's bmf). State: b (m) the fast part of sea level's departure from its fitted mean, U, V (kg/m/s) the
depth-integrated flow at the corners. Driven by the wind stress's departure from its fitted mean and by the water the network moves.
Every update is linear in the state, so autograd keeps nothing but constants."""
import os
import numpy as np, torch, torch.nn as nn, netCDF4
GRID = os.path.join(os.environ.get("OM2_ROOT", "/scratch/pawsey0364/txs156/OM2-emulator"), "rerun_step/output000/ocean/ocean_grid.nc")
RHO, G, NS, DT, GAM, CHUNK = 1035.0, 9.8, 80, 5400.0 / 80, 0.2, 10
SHARP, SHARP_UV = (float(x) for x in __import__("os").environ.get("SHARP", "0.00390625 0.00390625").split())      # on b, and on U and V. July 1990 on ACCESS-OM2 winds: cell-to-cell noise 0.28 cm (ACCESS-OM2 0.24; 1.11 without), 91% of its variability explained (82% without)
SHALLOW, DEEP, HANDOVER = 200.0, 1000.0, 10.0      # m, m, days: gravity acts on all the water the network moves where the sea is
# under SHALLOW deep, on none beyond DEEP (there sea level's slow part is held by the density, which is not modelled here)


class Barotropic(nn.Module):
    def __init__(self, device):
        super().__init__()
        with netCDF4.Dataset(GRID) as g:
            F = lambda k: torch.from_numpy(np.ma.filled(g[k][:], 0).astype(np.float64)).squeeze()
            ht, hu, dxu, dyu, at, cd, lat = (F(k) for k in ("ht", "hu", "dxu", "dyu", "area_t", "drag_coeff", "geolat_c")); dxt, dyt = F("dxt"), F("dyt")
        mir = lambda r: torch.roll(r.flip(-1), -1)       # the top row's corners lie on the fold: i is the same point as W - 2 - i
        for a in (dxu, dyu, cd, lat):
            a[-1] = 0.5 * (a[-1] + mir(a[-1]))
        hu[-1] = torch.minimum(hu[-1], mir(hu[-1]))
        um, tm = (hu > 0).double(), (ht > 0).double(); f = 2 * 7.2921e-5 * torch.sin(torch.deg2rad(lat))
        c1 = 0.5 * DT * f
        # MOM's smoothing of sea level (smooth_eta_t_laplacian, vel_micom_lap 0.05 m/s), once a 1.5 h step: gravity on this grid does not
        # see a checkerboard, so without it one builds up (2026-12-21: three times ACCESS-OM2's cell-to-cell noise after a year)
        k = tm * 0.05 * 2 * dxt * dyt / (dxt + dyt).clamp_min(1); av = lambda a, b: 0.5 * (a + b); e1 = lambda a: torch.roll(a, -1, 1)
        up = lambda a: torch.cat([a[1:], a[-1:].flip(1)])
        self.register_buffer("ke", (5400.0 * tm * e1(tm) * av(k, e1(k)) * av(dyt, e1(dyt)) / av(dxt, e1(dxt)).clamp_min(1)).to(device), persistent=False)
        self.register_buffer("kn", (5400.0 * tm * up(tm) * av(k, up(k)) * av(dxt, up(dxt)) / av(dyt, up(dyt)).clamp_min(1)).to(device), persistent=False)
        self.register_buffer("ia", (tm / at.clamp_min(1)).to(device), persistent=False)
        # and the sharper one MOM offers beside it (its biharmonic smoothing of sea level): x - SHARP L(L x), L the area-weighted
        # difference from the four ocean neighbours; a checkerboard (L = -8) falls by 64 SHARP a step, an 8-cell wave by ~1.4 SHARP
        low = lambda a, b: torch.minimum(a, b)
        self.register_buffer("le", (tm * e1(tm) * low(at, e1(at))).to(device), persistent=False)
        self.register_buffer("ln", (tm * up(tm) * low(at, up(at))).to(device), persistent=False)
        self.register_buffer("ue", (um * e1(um)).to(device), persistent=False)
        self.register_buffer("un", (um * torch.cat([um[1:], 0 * um[-1:]])).to(device), persistent=False)       # not across the fold (a vector there)
        share = (torch.log(DEEP / ht.clamp_min(1.0)) / np.log(DEEP / SHALLOW)).clamp(0, 1) * tm
        for n, x in dict(hx=0.5 * RHO * G * hu * um / dxu.clamp_min(1) * DT, hy=0.5 * RHO * G * hu * um / dyu.clamp_min(1) * DT, um=um,
                         c1=c1, c2=1 / (1 + c1 ** 2), dy=0.5 * dyu, dx=0.5 * dxu, ra=tm / at.clamp_min(1) / RHO * DT, tm=tm, share=share,
                         rhoh=RHO * hu.clamp_min(1.0), cdh=DT * cd / hu.clamp_min(1.0)).items():
            self.register_buffer(n, x.to(device), persistent=False)
        self.chunk = torch.compile(self._chunk, fullgraph=True, dynamic=False) if torch.device(device).type == "cuda" else self._chunk

    def fall(self, U, V):       # sea level's fall in a substep by the flow's divergence (m)
        a, b = U * self.dy, V * self.dx
        a = a + torch.cat([torch.zeros_like(a[:, :1]), a[:, :-1]], 1); b = b + torch.roll(b, 1, 2)
        return (a - torch.roll(a, 1, 2) + b - torch.cat([torch.zeros_like(b[:, :1]), b[:, :-1]], 1)) * self.ra

    def lap(self, x, e, n, i):
        y = torch.cat([x[:, 1:], x[:, -1:].flip(2)], 1); a, b = e * (torch.roll(x, -1, 2) - x), n * (y - x)
        return (a - torch.roll(a, 1, 2) + b - torch.cat([torch.zeros_like(b[:, :1]), b[:, :-1]], 1)) * i

    def sharp(self, x, e, n, i, s):
        return x - s * self.lap(self.lap(x, e, n, i), e, n, i)

    def smooth(self, x):
        n = torch.cat([x[:, 1:], x[:, -1:].flip(2)], 1); a, b = self.ke * (torch.roll(x, -1, 2) - x), self.kn * (n - x)
        return x + (a - torch.roll(a, 1, 2) + b - torch.cat([torch.zeros_like(b[:, :1]), b[:, :-1]], 1)) * self.ia

    def _chunk(self, b, U, V, X, Y, q, r):
        for _ in range(CHUNK):
            p = b + GAM * (q - self.fall(U, V)); n = torch.cat([p[:, 1:], p[:, -1:].flip(2)], 1)
            pe, ne = torch.roll(p, -1, 2), torch.roll(n, -1, 2)
            A = U + self.c1 * V + X - self.hx * (pe + ne - p - n); C = V - self.c1 * U + Y - self.hy * (n + ne - p - pe)
            U, V = self.c2 * (A + self.c1 * C) * r, self.c2 * (C - self.c1 * A) * r
            b = b + q - self.fall(U, V)
        return b, U, V

    def forward(self, b, U, V, tx, ty, dq):
        """one 1.5 h step: b, U, V (B, H, W) float64; tx, ty N/m2 at the corners; dq (m) the water moved into each cell over the step"""
        # the top row's corners i and W - 2 - i are one point seen from both sides: its vectors exactly opposite, else water leaks there
        one = lambda x: torch.cat([x[:, :-1], 0.5 * (x[:, -1:] - torch.roll(x[:, -1:].flip(2), -1, 2))], 1)
        tx, ty, U, V = one(tx), one(ty), one(U), one(V)
        r = self.um / (1 + self.cdh * torch.sqrt(((U * U + V * V) / self.rhoh ** 2).detach() + 0.05 ** 2))
        X, Y, q = DT * tx * self.um, DT * ty * self.um, dq / NS
        for _ in range(NS // CHUNK):
            b, U, V = self.chunk(b, U, V, X, Y, q, r)
        b = self.sharp(self.smooth(b), self.le, self.ln, self.ia, SHARP)
        if SHARP_UV > 0:
            U, V = (self.sharp(x, self.ue, self.un, self.um, SHARP_UV) for x in (U, V))
        return b, U, V
