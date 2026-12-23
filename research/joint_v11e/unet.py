"""
The forward UNet (v5, 2026-12-17): skip connections at every resolution, the full one included, and a padding that puts
every field where it sits on MOM's grid.

v3/v4's network had no full-resolution path: its finest features were 2x2 blocks, so it could not see, hence not damp,
2-3 cell stripes (open-ocean damping 0.00 a day at 2 cells, 2.9 at 8: exact/stride_test.py), and its answer near land
changed by 30-65% with where the coast fell in a block. And its fold mirrored the corner (U-point) velocities as tracer
cells (i -> W-1-i); ACCESS-OM2's obey i -> W-2-i about the top row itself, exactly (fold_check.py).

    unet(x, mask, grid_index) -> (B, C_out, H, W)

Padding, once, at the input (GridPad): the field unfolded across the tripole fold into real ghost rows, more than the
network's reach, so no layer needs to know of the fold; longitude periodic in every layer; south of row 0 land.
Shifts: the padded field is placed with an offset of 0-3 cells in i and j drawn for each sample and step, so no cell
keeps one place in the 4x4 blocks and what depends on that place averages out instead of building up.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

STRIDE = 4              # the coarsest grid's cell, in cells: offsets 0 .. STRIDE - 1
GHOST = 44              # rows beyond the field (the offset's southern ones included): the reach is < 41 (check_unet.py)


class PartialConv(nn.Module):
    """a convolution over the ocean cells, scaled by (cells / ocean cells) of each window; longitude periodic, zeros
    (land) beyond the first and last rows -> features, mask of the windows with any ocean"""

    def __init__(self, c_in, c_out, kernel=3, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, kernel, stride)
        self.kernel, self.stride = kernel, stride
        self.register_buffer("ones", torch.ones(1, 1, kernel, kernel), persistent=False)

    def pad(self, x):
        x = torch.cat([x[..., -1:], x, x[..., :1]], -1)
        return F.pad(x, (0, 0, 1, 1))

    def forward(self, x, mask):
        with torch.no_grad():
            wet = F.conv2d(self.pad(mask), self.ones.to(mask.dtype), stride=self.stride)
            scale = torch.where(wet > 0.5, self.kernel ** 2 / wet.clamp(min=1.0), torch.zeros_like(wet))
        return self.conv(self.pad(x * mask)) * scale.to(x.dtype), (wet > 0.5).to(mask.dtype)


def upsample(x):
    """x2, bilinear, longitude periodic"""
    x = torch.cat([x[..., -1:], x, x[..., :1]], -1)
    with torch.autocast(device_type=x.device.type, enabled=False):
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
    return x[..., 2:-2]


class GridPad(nn.Module):
    """places a field on the padded grid (H + GHOST, W) and takes the answer back.

    corner, vector: the input channels at the cells' corners (U-points), and those that change sign across the fold.
    Ghost row g (0 the first beyond the top row H-1): cell centres (H-1-g, W-1-i), corners (H-2-g, W-2-i)."""

    def __init__(self, H, W, channels, corner, vector, out_channels, out_corner):
        super().__init__()
        assert H % STRIDE == 0 and W % STRIDE == 0 and GHOST % STRIDE == 0
        self.H, self.W = H, W
        is_corner = torch.zeros(channels, dtype=torch.bool); is_corner[list(corner)] = True
        sign = torch.ones(channels); sign[list(vector)] = -1.0
        out_c = torch.zeros(out_channels, dtype=torch.bool); out_c[list(out_corner)] = True
        self.register_buffer("is_corner", is_corner, persistent=False)
        self.register_buffer("sign", sign, persistent=False)
        self.register_buffer("out_corner", out_c, persistent=False)

    def offsets(self, B, device, shift=None):
        """(B, 2) the offsets (j, i) of each sample: random, or `shift` for all"""
        if shift is not None:
            return torch.tensor([shift], device=device).expand(B, 2)
        return torch.randint(0, STRIDE, (B, 2), device=device)

    def forward(self, x, mask, offset):
        """x (B, C, H, W), mask (H, W) -> the same on the padded grid (B, C, H + GHOST, W), (B, 1, ...)"""
        H, W, B, C = self.H, self.W, x.shape[0], x.shape[1]
        J = torch.arange(H + GHOST, device=x.device)[None] - offset[:, :1]                      # (B, H'): the row it holds
        I = torch.remainder(torch.arange(W, device=x.device)[None] - offset[:, 1:], W)          # (B, W)
        south, north = J < 0, J >= H
        def where(top, mirror):     # the source cell of each padded cell, with this kind's mirror
            j = torch.where(north, top - (J - H), J).clamp(0, H - 1)
            i = torch.where(north[:, :, None], torch.remainder(mirror - I[:, None], W), I[:, None].expand(-1, J.shape[1], -1))
            return (j[:, :, None] * W + i).flatten(1)                                            # (B, H' W)
        centre, corner = where(H - 1, W - 1), where(H - 2, W - 2)
        idx = torch.where(self.is_corner[None, :, None], corner[:, None], centre[:, None])       # (B, C, H' W)
        s = torch.where(north[:, None, :, None], self.sign[None, :, None, None], torch.ones_like(self.sign)[None, :, None, None])
        y = torch.gather(x.flatten(2), 2, idx).view(B, C, H + GHOST, W) * s.to(x.dtype)
        m = torch.gather(mask.flatten()[None].expand(B, -1), 1, centre).view(B, 1, H + GHOST, W)
        m = m * (~south)[:, None, :, None].to(m.dtype)
        return y, m

    def back(self, y, offset):
        """the answer on the padded grid -> on the field's (B, C, H, W). The top row's corners are one point seen from
        both sides (i and W-2-i): their answer is the two's mean, opposite in sign, as ACCESS-OM2's velocities are"""
        H, W = self.H, self.W
        j = torch.arange(H, device=y.device)[None] + offset[:, :1]
        i = torch.remainder(torch.arange(W, device=y.device)[None] + offset[:, 1:], W)
        idx = (j[:, :, None] * W + i[:, None]).flatten(1)[:, None].expand(-1, y.shape[1], -1)
        x = torch.gather(y.flatten(2), 2, idx).view(y.shape[0], y.shape[1], H, W)
        top = x[:, :, -1:]
        other = torch.roll(top.flip(-1), -1, -1)                                                 # column i holds W-2-i
        top = torch.where(self.out_corner[None, :, None, None], 0.5 * (top - other), top)
        return torch.cat([x[:, :, :-1], top], 2)


class ForwardUNet(nn.Module):
    """full -> 1/2 -> 1/4 resolution and back, the features of each resolution joined to the decoder at the same one"""

    def __init__(self, c_in, c_out, shape, corner=(), vector=(), out_corner=(), full=32, width=64):
        super().__init__()
        w1, w2, w3 = width, 2 * width, 4 * width
        self.grid = GridPad(*shape, c_in, corner, vector, c_out, out_corner)
        self.c_in, self.c_out = c_in, c_out
        self.enc0 = PartialConv(c_in, full)                                  # full resolution
        self.enc1 = PartialConv(full, w1, 4, 2)                              # 1/2
        self.enc2 = PartialConv(w1, w2, 4, 2)                                # 1/4
        self.mid = nn.ModuleList([PartialConv(w2, w2), PartialConv(w2, w2), PartialConv(w2, w3),
                                  PartialConv(w3, w2), PartialConv(w2, w2), PartialConv(w2, w2)])
        self.dec1 = PartialConv(w2 + w2, w2)                                 # 1/4, with enc2's
        self.dec2 = PartialConv(w2 + w1, w1)                                 # 1/2, with enc1's
        self.dec3 = PartialConv(w1 + full, w1)                               # full, with enc0's
        self.out = PartialConv(w1, c_out)
        nn.init.zeros_(self.out.conv.weight); nn.init.zeros_(self.out.conv.bias)     # starts as no change

    def forward(self, x, mask, offset):
        """x (B, C_in, H, W), mask (H, W) 1 = ocean, offset (B, 2) (GridPad.offsets)"""
        x, m0 = self.grid(x, mask.to(x.dtype), offset)
        x = x.contiguous(memory_format=torch.channels_last)
        x0, _ = self.enc0(x, m0); x0 = F.gelu(x0)
        x1, m1 = self.enc1(x0, m0); x1 = F.gelu(x1)
        x2, m2 = self.enc2(x1, m1); x2 = F.gelu(x2)
        y = x2
        for layer in self.mid:
            y = F.gelu(layer(y, m2)[0])
        y = F.gelu(self.dec1(torch.cat([y, x2], 1), m2)[0])
        y = F.gelu(self.dec2(torch.cat([upsample(y), x1], 1), m1)[0])
        y = F.gelu(self.dec3(torch.cat([upsample(y), x0], 1), m0)[0])
        return self.grid.back(self.out(y, m0)[0], offset)
