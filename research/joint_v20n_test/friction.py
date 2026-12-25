"""v16c (2026-12-22): MOM5's horizontal friction on the surface currents, with ACCESS-OM2's own settings (input.nml):
ocean_lapgen_friction (vel_micom_iso 0.1 m/s, no Smagorinsky, restrict_polar_visc 0.35 poleward of 60, viscosity scaled by
L^4 / (L^4 + R^4), R MOM's Rossby radius) plus ocean_bihgen_friction (Smagorinsky k_smag_iso 2.0, vel_micom_iso 0.04 m/s,
NCAR western-boundary scaling, visc_crit_scale 0.25). Ported from MOM5's source (research/joint_v16c_src, lines in brackets):
the quarter-cell stress tensor of both schemes, MOM's divergence operators BDX_EU_smag / BDY_NU_smag, metric terms, the
biharmonic as two passes with sqrt of its viscosity, explicit in time over one 5400 s step (MOM's dtuv).
Departures from MOM, all small: the edge lengths dxue, dyun, dyue, dxun are great circles between MOM's own points (MOM sums
supergrid half-segments, not on Setonix); nothing crosses the tripolar fold (as baro.py); the 5-point bottom replacement at
single-level columns is left out; R is a monthly climatology (research/joint_v16c/rossby.py) rather than the day's."""
import os
import numpy as np, torch, torch.nn as nn, netCDF4

GRID = os.path.join(os.environ.get("OM2_ROOT", "/scratch/pawsey0364/txs156/OM2-emulator"), "rerun_step/output000/ocean/ocean_grid.nc")
ROSSBY = os.path.join(os.environ.get("OM2_RESEARCH", os.path.join(os.environ.get("OM2_ROOT", "/scratch/pawsey0364/txs156/OM2-emulator"), "research")), "joint_v16c/rossby_monthly.pt")
DT = 5400.0
N_FIXED = 2e-3      # s-1, v20 full: the buoyancy frequency behind the Rossby radius (see HorizontalFriction)
EARTH = 6.371e6


def great_circle(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = (np.deg2rad(x) for x in (la1, lo1, la2, lo2))
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * EARTH * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def ncar_scaling(umask, dxtn):
    """ocean_bihgen_friction ncar_boundary_scale (B1531-1696) at k = 1: distance east of each row's western boundary (land
    then ocean), 0 for the first ncar_vconst_5 = 5 cells, then summed dxtn; r = 1 + exp(-(2e-8 dist_cm)^2), / its ocean
    minimum, squared (ncar_rescale_power 2)"""
    H, W = umask.shape
    dist = np.full((H, W), 1e8)                       # rows with no western boundary: dist_max (1e10 cm)
    for j in range(H):
        m = umask[j] > 0
        wb = [i for i in range(W) if not m[i] and m[(i + 1) % W]]
        if not wb:
            continue
        d = np.full(W, np.nan)
        for start in wb:                              # walk east from each boundary over its ocean stretch
            acc, i, n = 0.0, start, 0
            while True:
                if n <= 5:
                    acc = 0.0
                else:
                    acc = acc + dxtn[j, i]
                if np.isnan(d[i]) or acc < d[i]:
                    d[i] = acc
                n += 1; i = (i + 1) % W
                if i == start or (n > 1 and not m[i] and m[(i + 1) % W]):
                    break
        dist[j] = np.where(np.isnan(d), 1e8, d)
    r = umask * (1 + np.exp(-(2e-8 * dist * 100.0) ** 2))
    rmin = r[umask > 0].min()
    return (r / rmin) ** 2 * umask


class HorizontalFriction(nn.Module):
    def __init__(self, device):
        super().__init__()
        with netCDF4.Dataset(GRID) as g:
            F = lambda k: np.ma.filled(g[k][:], 0).astype(np.float64).squeeze()
            dxu, dyu, dxt, dyt, dau, kmu = F("dxu"), F("dyu"), F("dxt"), F("dyt"), F("area_u"), F("kmu")
            lac, loc, lat_, lot = F("geolat_c"), F("geolon_c"), F("geolat_t"), F("geolon_t")
        um = (kmu > 0).astype(np.float64)
        # land-only tiles are blank in ocean_grid.nc (positions too) and dx, dy are blank on all land: fill dx, dy with the
        # row's median, and where an end of an edge is blank use the U cell's own width (they agree within ~1% at 1 degree)
        def fill(a):
            out = a.copy(); good = a > 0; med = np.median(a[good])
            for j in range(a.shape[0]):
                out[j][~good[j]] = np.median(a[j][good[j]]) if good[j].any() else med
            return out
        dxu_f, dyu_f, dxt_f, dyt_f = fill(dxu), fill(dyu), fill(dxt), fill(dyt)
        vc, vt = (lac != 0) | (loc != 0), (lat_ != 0) | (lot != 0)
        E = lambda a: np.roll(a, -1, 1)
        Nn = lambda a: np.concatenate([a[1:], a[-1:]])
        dxue = np.where(vc & E(vc), great_circle(lac, loc, E(lac), E(loc)), 0.5 * (dxu_f + E(dxu_f)))                  # U(i) -> U(i+1)
        dyun = np.where(vc & Nn(vc), great_circle(lac, loc, Nn(lac), Nn(loc)), 0.5 * (dyu_f + Nn(dyu_f))); dyun[-1] = dyu_f[-1]
        dyue = np.where(E(vt) & Nn(E(vt)), great_circle(E(lat_), E(lot), Nn(E(lat_)), Nn(E(lot))), dyu_f); dyue[-1] = dyu_f[-1]
        dxun = np.where(Nn(vt) & Nn(E(vt)), great_circle(Nn(lat_), Nn(lot), Nn(E(lat_)), Nn(E(lot))), dxu_f); dxun[-1] = dxu_f[-1]
        dxue, dyun, dyue, dxun = (np.maximum(a, 1.0) for a in (dxue, dyun, dyue, dxun))
        dau = np.where(dau > 0, dau, dxu_f * dyu_f)
        ok = um > 0
        self.check = dict(dxue_over_dxu=np.median((dxue / dxu_f)[ok]), dyun_over_dyu=np.median((dyun / dyu_f)[ok]),
                          dyue_over_dyu=np.median((dyue / dyu_f)[ok]), dxun_over_dxu=np.median((dxun / dxu_f)[ok]),
                          worst=max(np.abs(np.log((dxue / dxu_f)[ok])).max(), np.abs(np.log((dyun / dyu_f)[ok])).max()))
        dh2dx = (dyue - np.roll(dyue, 1, 1)) / dau                                       # ocean_grids 984-988
        dh1dy = (dxun - np.concatenate([dxun[:1], dxun[:-1]])) / dau                     # 998-1002
        L = 2 * dxu * dyu / np.maximum(dxu + dyu, 1) * um                                # the MICOM length
        dxdy = 1 / (1 / dxu_f ** 2 + 1 / dyu_f ** 2)
        # MOM sets the stability limits from each cell's own size; the stencils reach 1 (Laplacian) and 2 (biharmonic) cells
        # out, and where cell sizes jump (the 65 N seam of the tripolar grid, Foxe Basin) a neighbour's smaller size governs:
        # the cell's limit there removed 195% of a checkerboard per step. So each limit uses the smallest dxdy in reach
        def low(a, r):
            out = a.copy()
            for di in range(-r, r + 1):
                for dj in range(-r, r + 1):
                    sh = np.roll(a, di, 1)
                    sh = np.concatenate([sh[:1].repeat(max(dj, 0), 0), sh, sh[-1:].repeat(max(-dj, 0), 0)])[max(-dj, 0) + max(dj, 0) - max(dj, 0):][:a.shape[0]] if dj else sh
                    out = np.minimum(out, sh)
            return out
        dxdy_l, dxdy_b = low(dxdy, 1), low(dxdy, 2)
        crit_l = 0.5 * dxdy_l / DT * np.where(np.abs(lac) > 60.0, 0.35, 1.0)              # L736-747
        crit_b = 0.25 * 0.125 * dxdy_b ** 2 / DT                                           # B749-753
        back_l = np.minimum(0.1 * L, crit_l)                                             # L787-838
        back_b = np.minimum(0.04 * L ** 3 * ncar_scaling(um, dxu), crit_b)               # B675-787
        fsmag = um * 0.125 * (2.0 / np.pi) ** 2 * L ** 4                                 # B649-653
        # v20 full (2026-12-24): MOM's Rossby radius from a fixed stratification, not ACCESS-OM2's monthly bv_freq (rossby.py).
        # MOM: c = int N dz / pi, R = min(c / |f|, sqrt(c / (2 beta))), bounded 15-100 km. Here N = N_FIXED (2e-3 s-1, a
        # typical ocean value: c = 2.5 m/s over 4 km, as the observed first baroclinic speed) over min(depth, 4000 m): the
        # step reads no ACCESS-OM2 output. R then depends on latitude and depth only, the same every month
        with netCDF4.Dataset(GRID) as g_:
            ht_ = np.ma.filled(g_["ht"][:], 0).astype(np.float64)
        om_ = 7.292e-5; f_ = 2 * om_ * np.sin(np.deg2rad(lat_)); beta_ = 2 * om_ * np.cos(np.deg2rad(lat_)) / EARTH
        c_ = N_FIXED * np.minimum(ht_, 4000.0) / np.pi
        R1 = np.minimum(c_ / (np.abs(f_) + 1e-20), np.sqrt(c_ / (2 * beta_ + 1e-20)))
        R = np.repeat((np.clip(R1, 15e3, 100e3) * um)[None], 12, 0)                     # (12, H, W), as the monthly table was
        scale = L ** 4 / (L ** 4 + R ** 4 + 1e-20)                                       # L1042-1053
        north = np.ones_like(um); north[-1] = 0.0                                        # nothing across the fold
        T = lambda x: torch.tensor(x, dtype=torch.float64, device=device)
        for k, v in dict(um=um, dxuer=1 / dxue, dyunr=1 / dyun * north, dyunr_s=np.concatenate([np.zeros_like(dyun[:1]), 1 / dyun[:-1]]),
                         dh2dx=dh2dx, dh1dy=dh1dy, mq=0.25 * dau, north=north,
                         ex=dyue / dxue, ny=dxun / dyun * north, ix=1 / (dau * dyu_f), iy=1 / (dau * dxu_f),
                         crit_b=crit_b, back_b=back_b, fsmag=fsmag, lap_a=scale * back_l[None]).items():
            self.register_buffer(k, T(v), persistent=False)

    def gradients(self, q):
        """the four one-sided differences of q (B, H, W) about each U point: x to the west / east, y to the south / north"""
        e, w = torch.roll(q, -1, -1), torch.roll(q, 1, -1)
        n = torch.cat([q[..., 1:, :], torch.zeros_like(q[..., :1, :])], -2)
        s = torch.cat([torch.zeros_like(q[..., :1, :]), q[..., :-1, :]], -2)
        return (q - w) * torch.roll(self.dxuer, 1, -1), (e - q) * self.dxuer, (q - s) * self.dyunr_s, (n - q) * self.dyunr

    def strains(self, u, v):
        """tension and strain at the 4 quarter cells (ip, jq) as [ip][jq] (L1092-1175)"""
        ux, uy, vx, vy = self.gradients(u), self.gradients(v), None, None
        vx = self.gradients(v)
        tm = -u * self.dh2dx + v * self.dh1dy
        sm = -u * self.dh1dy - v * self.dh2dx
        ten = [[ux[ip] - vx[2 + jq] + tm for jq in (0, 1)] for ip in (0, 1)]
        stn = [[vx[ip] + ux[2 + jq] + sm for jq in (0, 1)] for ip in (0, 1)]
        return ten, stn

    def divergence(self, ten, stn, A):
        """MOM's assembly of the quarter-cell stresses into the u and v tendencies (L1234-1257), A [ip][jq] viscosities"""
        sxx = [[A[ip][jq] * ten[ip][jq] for jq in (0, 1)] for ip in (0, 1)]
        sxy = [[A[ip][jq] * stn[ip][jq] for jq in (0, 1)] for ip in (0, 1)]
        E = lambda a: torch.roll(a, -1, -1)
        Nn = lambda a: torch.cat([a[..., 1:, :], torch.zeros_like(a[..., :1, :])], -2)
        S = lambda a: torch.cat([torch.zeros_like(a[..., :1, :]), a[..., :-1, :]], -2)
        fx = lambda s: (s[1][0] + s[1][1]) * self.mq + E((s[0][0] + s[0][1]) * self.mq)
        fy = lambda s: (s[0][1] + s[1][1]) * self.mq + Nn((s[0][0] + s[1][0]) * self.mq)
        bdx = lambda a: (self.ex * a - torch.roll(self.ex * a, 1, -1)) * self.ix
        bdy = lambda a: (self.ny * a - S(self.ny * a)) * self.iy
        tu = (bdx(fx(sxx)) + bdy(fy(sxy))) * self.um
        tv = (bdx(fx(sxy)) - bdy(fy(sxx))) * self.um
        return tu, tv

    def tendency(self, u, v, month):
        """du/dt, dv/dt (m/s2) of MOM's Laplacian plus biharmonic friction; u, v (B, H, W) m/s at the corners, month (B,) 0-11"""
        u, v = u * self.um, v * self.um
        ten, stn = self.strains(u, v)
        a_l = self.lap_a[month]
        lap = self.divergence(ten, stn, [[a_l, a_l], [a_l, a_l]])
        a_b = [[torch.sqrt(torch.minimum(self.crit_b, self.back_b + self.fsmag * torch.sqrt(ten[i][j] ** 2 + stn[i][j] ** 2 + 1e-30)) + 1e-30) for j in (0, 1)] for i in (0, 1)]
        l1, l2 = self.divergence(ten, stn, a_b)                                          # B1080-1180 (rho_dzu uniform: dropped)
        t2, s2 = self.strains(l1, l2)
        b1, b2 = self.divergence(t2, s2, a_b)                                            # B1186-1288, the same sqrt viscosity
        return lap[0] - b1, lap[1] - b2

    def forward(self, u, v, month):
        du, dv = self.tendency(u, v, month)
        return (u + DT * du) * self.um, (v + DT * dv) * self.um
