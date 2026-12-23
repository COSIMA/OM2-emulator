"""continuous (Morlet) wavelet spectral loss, along i and along j, over the ocean cells only"""
import math
import torch
from fast import WaveletLoss


class MorletLoss(WaveletLoss):
    """mean squared difference of log10 wavelet energy, over wavelengths 2-128 cells (PER_OCTAVE a doubling) and over the ocean.
    Land and gaps: the wavelet is corrected at each cell so that it has zero mean over the ocean cells it sees (Frick's
    adaptive wavelet), so a constant field has no energy at a coast. The energy is smoothed by a Gaussian of SMOOTH wavelengths
    in both directions. Coarse scales are evaluated every ~quarter wavelength. Real matrices, no FFT."""
    GHOST, K0, MIN_SEEN = 192, 3.0, 0.1         # K0 3: half the usual width, so that coasts get their share

    def __init__(self, mask, mask_u, corner, n_vars, per_octave=4, smooth=2.0):
        is_u = torch.zeros(n_vars, dtype=torch.bool); is_u[list(corner)] = True
        self.is_u, self.H, self.W = is_u, *mask.shape
        m = torch.where(is_u[:, None, None], mask_u.cpu().float()[None], mask.cpu().float()[None])
        self.m = self.extend(m[None], sign=1.0)                                        # (1, P, H', W)
        self.lam = [2.0 * 2 ** (n / per_octave) for n in range(6 * per_octave + 1)]
        self.ops = [(d, lam, *self.build(d, lam, smooth)) for d in (-1, -2) for lam in self.lam]
        self.device = torch.device("cpu")

    def build(self, d, lam, smooth):
        H, W, Hx = self.H, self.W, self.m.shape[-2]; s = max(1, int(lam / 4))
        ji, jj = torch.arange(0, W, s).float(), torch.arange(0, H, s).float()           # where it is evaluated
        def dist(out, n, period):
            x = torch.arange(n).float()[None] - out[:, None]
            return torch.remainder(x + period / 2, period) - period / 2 if period else x
        x = dist(ji, W, W) if d == -1 else dist(jj, Hx, None)
        sig = self.K0 * lam / (2 * math.pi)
        h = torch.exp(-0.5 * (x / sig) ** 2) * (x.abs() < 5 * sig); h = h / math.sqrt(2 * math.pi) / sig
        c, q = h * torch.cos(2 * math.pi * x / lam), h * torch.sin(2 * math.pi * x / lam)
        m = self.m if d == -2 else self.m[..., :H, :]
        ap = (lambda K, z: z @ K.T) if d == -1 else (lambda K, z: K @ z)
        seen = ap(h, m); den = seen.clamp_min(1e-6)
        here = self.m[..., :H, :]
        # evaluated on (H, W/s) along i, (H/s, W) along j; then thin the other direction too
        pick = here[..., ::s] if d == -1 else here[..., ::s, :]
        ok = pick * (seen >= self.MIN_SEEN).float()
        a = smooth * lam
        def gauss(out, at, period):
            y = at[None] - out[:, None]
            if period: y = torch.remainder(y + period / 2, period) - period / 2
            return torch.exp(-0.5 * (y / a) ** 2) * (y.abs() < 4 * a)
        gi = gauss(ji, ji if d == -1 else torch.arange(W).float(), W)                  # (w, columns in)
        gj = gauss(jj, jj if d == -2 else torch.arange(H).float(), None)               # (h, rows in)
        wide = gj @ ok @ gi.T
        score = here[..., ::s, ::s] * (wide > 0.05 * gj.sum(1)[:, None] * gi.sum(1)[None]).float()
        return h, c, q, ap(c, m) / den, ap(q, m) / den, ok / den.square(), gi, gj, score / wide.clamp_min(1e-6), score

    def __call__(self, pred, target, mask=None, parts=False):
        if pred.device != self.device:
            self.device = pred.device; self.m = self.m.to(self.device)
            self.ops = [(d, lam, *(z.to(self.device) for z in op)) for d, lam, *op in self.ops]
        x = torch.stack([pred.float(), target.float()]); xi, xj = x * self.m[..., :self.H, :], self.extend(x) * self.m
        out = []
        for d, lam, h, c, q, mc, mq, w, gi, gj, inv, score in self.ops:
            z = xi if d == -1 else xj
            ap = (lambda K: z @ K.T) if d == -1 else (lambda K: (z.mT @ K.T).mT)
            low = ap(h); e = ((ap(c) - mc * low).square() + (ap(q) - mq * low).square()) * w
            e = ((e @ gi.T).mT @ gj.T).mT * inv                                                  # (2, B, P, h, w), local energy
            n = score.sum((-1, -2), keepdim=True)
            floor = 1.0e-3 * e[1].sum((-1, -2), keepdim=True) / n + 1.0e-20
            r = (torch.log10(e[0] + floor) - torch.log10(e[1] + floor)).square()
            out.append((r * score).sum((-1, -2)) / n[..., 0, 0])
        out = torch.stack(out)
        return out if parts else out.mean()
