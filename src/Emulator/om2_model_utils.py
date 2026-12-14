"""
Machine Learning modules for OM2 emulator.

This module contains neural network components for building
and training autoencoder models on ACCESS-OM2 data.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import lightning as L


class PartialConv2d(nn.Module):
    """
    A convolution that sees only ocean cells: a partial convolution (Liu et al. 2018,
    "Image Inpainting for Irregular Holes Using Partial Convolutions").

    `forward(x, mask)` -> (out, `new_mask`)
        x        : (B, C_in, H, W)
        mask     : (B, 1, H, W), or (1, 1, H, W) shared by the whole batch; 1 = ocean, 0 = land
        out      : (B, C_out, H_out, W_out)
        new_mask : 1 wherever the convolution window held at least one ocean cell

    Three steps:
    1. Pad x and the mask with `padding` cells on every side, following the ACCESS-OM2 tripolar grid:
         * east/west: longitude is periodic, so the columns wrap around. (With non-periodic padding the
           seam acted as a coastline neither side could see across; in the autoregressive OHC emulator
           98% of the fastest-growing perturbation sat at that seam.)
         * north: the tripole fold. Top-row cell i neighbours top-row cell nx - 1 - i, so the ghost rows
           above the top row are the top rows reversed in x and in y. Across the fold the grid's x and y
           directions reverse, so a vector's grid components change sign there: fold_sign (C_in,), -1 for
           the input channels that are such components (u, v, the wind stress), multiplies the ghost rows.
           For a deeper layer's features the UNet fixes one: its second half of channels are odd (-1) at the
           fold, the first half even (`fold_parity`). Declaring a parity is not enough: the weights must give
           every feature that parity, or the ghost rows are not what the layer computes across the fold. With
           `out_sign` (C_out,) the kernel is constrained to it (below), and the padding is then exact at every
           layer: the network computes the same as on a grid where the fold is an ordinary interior line.
         * south (Antarctica): rows of zeros, marked as land, so the edge acts as a coastline.
    2. Convolve x * mask, i.e. with land set to 0.
    3. Multiply by (cells in the window) / (ocean cells in the window), so values next to a coast are
       not damped by the land around them. 0 where the window holds no ocean cell.

    The fold constraint (with both `fold_sign` and `out_sign`). Across the fold the grid is turned by 180 degrees:
    the far side, seen from the near side, is the field reversed in x and y with each channel times its sign. A
    convolution keeps that symmetry only if each kernel, turned by 180 degrees, is itself times out_sign x in_sign:
    even -> even and odd -> odd kernels symmetric, even -> odd and odd -> even antisymmetric. The weights used are
    (W + s_out s_in rot180(W)) / 2, the nearest such kernel, and odd outputs have no bias. Both stride-2 4x4 layers
    keep the symmetry too, as each coarse grid is symmetric about the fold (UNet design notes). Trained without it,
    the native joint network's output on the fold rows differed from its output with the fold unfolded into an
    interior line by 0.7-0.9 x its rms, and the free runs' currents ran away at fold cells from the first month
    (research/joint/diag/rotation.py, 2026-12-14).
    """

    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1, fold_sign=None, out_sign=None):
        super().__init__()
        self.padding = padding
        self.stride = stride
        self.register_buffer("fold_sign", None if fold_sign is None else
                             torch.as_tensor(fold_sign, dtype=torch.float32).view(-1, 1, 1), persistent=False)
        # The fold constraint: s_out x s_in per kernel (C_out, C_in, 1, 1), and which outputs keep a bias (the even).
        rot_sign = keep_bias = None
        if fold_sign is not None and out_sign is not None:
            s_in = torch.as_tensor(fold_sign, dtype=torch.float32)
            s_out = torch.as_tensor(out_sign, dtype=torch.float32)
            rot_sign = (s_out[:, None] * s_in[None, :])[:, :, None, None]
            keep_bias = (s_out > 0).float()
        self.register_buffer("rot_sign", rot_sign, persistent=False)
        self.register_buffer("keep_bias", keep_bias, persistent=False)
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, stride=stride)
        # Counts the ocean cells in every window: all-ones weights, never trained.
        self.mask_conv = nn.Conv2d(1, 1, kernel_size=kernel_size, stride=stride, bias=False)
        self.mask_conv.weight.data[:] = 1.0
        self.mask_conv.requires_grad_(False)
        self.kernel_area = kernel_size * kernel_size
        self.eps = 1e-6                     # keeps (cells / ocean cells) finite; windows with no ocean give 0 anyway

    def forward(self, x, mask):
        return self.valid(*self.pad(x, mask, self.padding))

    def pad(self, x, mask, p):
        """x, mask padded with p cells on every side, on the tripolar grid (step 1 above), the ghost rows across the fold
        signed by this layer's fold_sign."""
        # 1. Padding. Along y: [p zero rows (south), field, fold rows (north)], the fold rows being the top
        # p rows flipped in y and x (rows run south to north). Along x: [last p columns, field, first p
        # columns], i.e. longitude wraps around. Built with torch.cat only: the same values as
        # F.pad(mode="circular"), which copies with a slow strided kernel (training step 9% faster).
        x_fold = torch.flip(x[..., -p:, :], dims=(-2, -1))
        if self.fold_sign is not None:
            x_fold = x_fold * self.fold_sign.to(x_fold.dtype)
        x = torch.cat([x.new_zeros(*x.shape[:-2], p, x.shape[-1]), x, x_fold], dim=-2)
        x = torch.cat([x[..., -p:], x, x[..., :p]], dim=-1)
        mask_fold = torch.flip(mask[..., -p:, :], dims=(-2, -1))
        mask = torch.cat([mask.new_zeros(*mask.shape[:-2], p, mask.shape[-1]), mask, mask_fold], dim=-2)
        mask = torch.cat([mask[..., -p:], mask, mask[..., :p]], dim=-1)
        return x, mask

    def valid(self, x, mask):
        """steps 2 and 3 on an already padded x, mask: the output is (kernel_size - 1) / stride cells smaller"""
        # 2 and 3. Convolve the ocean cells only, and scale up by (cells / ocean cells) in each window.
        ocean_cells = self.mask_conv(mask)
        scale = torch.where(ocean_cells > 0, self.kernel_area / (ocean_cells + self.eps), torch.zeros_like(ocean_cells))
        new_mask = (ocean_cells > 0).to(mask.dtype)
        weight, bias = self.conv.weight, self.conv.bias
        if self.rot_sign is not None:
            weight = 0.5 * (weight + self.rot_sign * torch.flip(weight, dims=(-2, -1)))
            bias = bias * self.keep_bias
        return F.conv2d(x * mask, weight, bias, stride=self.stride) * scale, new_mask

def upsample_on_grid(x, size, fold_sign=None):
    """
    Bilinear upsampling of x (B, C, h, w) to size = (H, W) on the ACCESS-OM2 tripolar grid, with the
    same neighbours as `PartialConv2d`:
      * longitude (the last dimension) is periodic: one column is wrapped around on each side, so the
        east and west edges interpolate across the seam. W must be a whole multiple of w.
      * north: the tripole fold. One ghost row, the top row reversed in x, is added above the top row,
        so the output rows nearest the fold interpolate towards their fold neighbours instead of
        copying the top row. (South is left as it was: the edge row is repeated.)
    `fold_sign` (C,): the ghost row's sign per channel (the zipper, `fold_parity`).
    The ghost rows and columns are cut off again afterwards. The interpolation is given the true scale
    factors, so every output cell samples the same input position as plain `F.interpolate(x, size)`.
    """
    h, w = x.shape[-2:]
    scale_x = size[1] // w                  # e.g. 2: every input column becomes 2 output columns
    ghost = torch.flip(x[..., -1:, :], dims=(-1,))                       # north ghost row: the fold
    if fold_sign is not None:
        ghost = ghost * fold_sign.to(device=ghost.device, dtype=ghost.dtype).view(-1, 1, 1)
    x = torch.cat([x, ghost], dim=-2)
    x = torch.cat([x[..., -1:], x, x[..., :1]], dim=-1)                  # wrap one column each side
    # Under autocast PyTorch runs every interpolation in 32-bit (bicubic needs it, pytorch #121324), converting
    # the 16-bit activations up and back down. Bilinear is fine in 16-bit, so autocast is off here and the
    # interpolation keeps the input's precision.
    with torch.autocast(device_type=x.device.type, enabled=False):
        x = F.interpolate(x, scale_factor=(size[0] / h, scale_x), mode="bilinear", align_corners=False,
                          recompute_scale_factor=False)
    return x[..., :size[0], scale_x:scale_x + size[1]]


# The below is a Lightning wrapper that is used to train the autoencoder. 
# This was implemented so that we could interface with PET's training workflow
# Which uses Lightning. 

# See GH issue: https://github.com/ACCESS-Community-Hub/PyEarthTools/issues/266
# NB: This wrapper should probably also move out of this notebook

class LightningWrapper(L.LightningModule):
    def __init__(self, model, mask, lr=1e-4):
        super().__init__()
        self.model = model
        self.lr = lr
        self.criterion = nn.L1Loss()

        # Persist mask with device movement/checkpoints
        self.register_buffer(
            "mask",
            torch.as_tensor(mask, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        )

    def forward(self, x):
        # x: [B, C, H, W]
        mask = self.mask.expand(x.shape[0], 1, x.shape[2], x.shape[3])
        return self.model(x, mask)
        
    def _shared_step(self, batch):
        x = batch[0] if isinstance(batch, (tuple, list)) else batch
        if x.ndim == 5 and x.shape[1] == 1:
            x = x[:, 0]
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        x_hat = self.forward(x)
        mask = self.mask.expand_as(x[:, :1])
        loss = torch.abs(x_hat - x)
        return (loss * mask).sum() / mask.sum().clamp_min(1.0)
    
    def training_step(self, batch, batch_idx):
        loss = self._shared_step(batch)
        self.log("train_loss", loss, prog_bar=True)
        return loss
    
    def validation_step(self, batch, batch_idx):
        loss = self._shared_step(batch)
        self.log("valid_loss", loss, prog_bar=True)
        return loss
    
    def test_step(self, batch, batch_idx):
        loss = self._shared_step(batch)
        self.log("test_loss", loss, prog_bar=True)
        return loss

    def predict_step(self, batch, batch_idx):
        x = batch[0] if isinstance(batch, (tuple, list)) else batch

        if x.ndim == 5 and x.shape[1] == 1:
            x = x[:, 0]
            
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

        x_hat = self.forward(x)

        return {
            "x": x.detach().cpu(),
            "x_hat": x_hat.detach().cpu(),
        }


    def configure_optimizers(self):
        return optim.Adam(self.parameters(), lr=self.lr)

        # Define the Autoencoder using PyTorch -- probably should also be moved out :) 

class AutoEncoder(nn.Module):

    def __init__(self,
                 input_channel_count=2,
                 output_channel_count=2):

        super(AutoEncoder, self).__init__()

        # ---------- Encoder ----------
        self.enc1 = PartialConv2d(input_channel_count, 16, kernel_size=4, stride=2, padding=1)
        self.enc2 = PartialConv2d(16, 32, kernel_size=3, stride=2, padding=1)
        self.enc3 = PartialConv2d(32, 64, kernel_size=7, stride=1, padding=3)

        # ---------- Decoder ----------
        self.dec1 = PartialConv2d(64, 32, kernel_size=7, stride=1, padding=3)
        self.dec2 = PartialConv2d(32, 16, kernel_size=3, stride=1, padding=1)
        self.dec3 = PartialConv2d(16, output_channel_count, kernel_size=4, stride=1, padding=2)

        self.relu = nn.ReLU()
    
    def encode(self, x, mask):
        """Encoder: returns latent representation and updated mask"""
        x, mask = self.enc1(x, mask)
        x = self.relu(x)
        x, mask = self.enc2(x, mask)
        x = self.relu(x)
        x, mask = self.enc3(x, mask)
        x = self.relu(x)
        return x, mask
    
    def decode(self, x, mask):
        """Decoder: takes latent representation and reconstructs output"""
        # upsample 1
        x = upsample_on_grid(x, (2 * x.shape[-2], 2 * x.shape[-1]))
        mask = F.interpolate(mask, scale_factor=2, mode="nearest")

        x, mask = self.dec1(x, mask)
        x = self.relu(x)

        # upsample 2
        x = upsample_on_grid(x, (2 * x.shape[-2], 2 * x.shape[-1]))
        mask = F.interpolate(mask, scale_factor=2, mode="nearest")

        x, mask = self.dec2(x, mask)
        x = self.relu(x)

        # final conv
        x, mask = self.dec3(x, mask)

        # Note that here we were using nn.Sigmoid, which 
        # Forces the prediction to be positive, hence the single-signed estimates.
        reconstructed = x
        
        return reconstructed, mask
    
    def forward(self, x, mask):
        # Store input size for later
        input_h, input_w = x.shape[2], x.shape[3]

        # Encoder
        latent, latent_mask = self.encode(x, mask)

        # Decoder
        reconstructed, final_mask = self.decode(latent, latent_mask)
        
        # Crop to match input size (handles rounding errors from upsampling)
        reconstructed = reconstructed[:, :, :input_h, :input_w]

        return reconstructed


def fold_parity(channels):
    """The zipper: each hidden feature's sign across the tripole fold (UNet). The first half of a layer's channels
    are even (+1: scalars, the same seen from either side), the second half odd (-1: grid components of a direction,
    which reverses across the fold). Without it every deeper layer met its fold neighbours' features unsigned, and the
    pilot joint free run's errors on the fold row were 2-3x the rows below in column heat, surface currents and ice
    volume, not in SST or salt (research/joint/figs/fold_check2.py, 2026-12-13)."""
    return torch.cat([torch.ones(channels - channels // 2), -torch.ones(channels // 2)])


def fold_gate(x):
    """The UNet's non-linearity, which keeps each channel's fold parity (`fold_parity`): ReLU on the even first half;
    the odd second half gated, odd channel k times sigmoid(even channel k). A ReLU on an odd channel would not be odd
    (ReLU(-x) != -ReLU(x)), and the next layer's fold padding would then be wrong; a gate that is even times an odd
    value is odd."""
    n_odd = x.shape[1] // 2
    even, odd = x[:, :x.shape[1] - n_odd], x[:, x.shape[1] - n_odd:]
    return torch.cat([F.relu(even), odd * torch.sigmoid(even[:, :n_odd])], dim=1)


class UNet(nn.Module):
    """
    Mask-aware U-Net: two stride-2 encoder levels, a bottleneck, and a decoder with skip connections at
    every resolution. Every convolution is a `PartialConv2d`, so land never enters the computation.

    `forward(x, mask)` -> (B, `output_channel_count`, H, W)
        x    : (B, input_channel_count, H, W) inputs (prior states, forcing, [noise])
        mask : (1, 1, H, W) or (B, 1, H, W) ocean mask, 1 = ocean

    Channel widths scale with the number of inputs, so adding predictors widens the network instead of
    squeezing them through a fixed bottleneck:
        level 1 (1/2 resolution)   : width_multiplier * width_channel_count   (32 for 8 inputs and 4)
        level 2 (1/4 resolution)   : 2 x level 1
        bottleneck (1/4 resolution): 4 x level 1
    `width_channel_count` defaults to `input_channel_count`. Setting it lets extra inputs (the noise
    channels of the CRPS ensemble) leave every layer but the first unchanged, so a trained network's
    weights still fit. `vector_inputs`: the input channels that are grid components of vectors (u, v, wind
    stress); the first layer's fold padding flips their sign (`PartialConv2d` `fold_sign`). Without it, the
    native free runs' currents ran away next to the fold (u 1.09 m/s at 89.8N where ACCESS-OM2 has ~0.001) and
    the columns there drifted out of range. `vector_outputs`: likewise the outputs that are grid components of
    vectors (currents, transports across east or north faces). Every layer's kernels and its non-linearity
    (`fold_gate`) keep each channel's fold parity, so the fold padding is exact throughout (`PartialConv2d`).

    Design notes:
      * The bottleneck (enc3a-c) and the first decoder layer (dec1a-c) are each three 3x3 convolutions
        with fold_gate after each: together a 7x7 window (3 -> 5 -> 7), with 27 instead of 49 weights per
        channel pair and two extra non-linearities.
      * The output layer sees only the upsampled decoder features, not the raw input: fed the raw input
        as well, it learned a sharpening stencil that grew grid-scale noise by ~17% per step. The
        residual wrapper (next = state + output) carries the state's grid-scale content forward instead.
      * Both stride-2 layers are 4x4 with padding 1, so every coarse cell is centred between two finer
        cells and each coarse grid is symmetric about the tripole fold: coarse cell j's fold neighbour
        is cell n - 1 - j, which is what the fold padding assumes. With a 3x3 stride-2 layer the 1/4
        resolution cells sit on every other 1/2 resolution cell, whose fold neighbours are the cells in
        between, so all six bottleneck layers saw a neighbour one 1/2 resolution cell away from the true
        one across the fold (in x and y), and the bilinear upsampling assumed centres half a cell off.
    """

    def __init__(self,
                 input_channel_count=2,
                 output_channel_count=2,
                 width_multiplier=4,
                 width_channel_count=None,
                 vector_inputs=(),
                 vector_outputs=()):
        super().__init__()
        fold_sign = torch.ones(input_channel_count)
        fold_sign[list(vector_inputs)] = -1.0
        out_sign = torch.ones(output_channel_count)
        out_sign[list(vector_outputs)] = -1.0

        # Channel widths, scaled from the number of (physical) input channels.
        width1 = int(round(width_multiplier * (width_channel_count or input_channel_count)))  # 1/2 resolution
        width2 = 2 * width1                                                                     # 1/4 resolution
        latent_width = 4 * width1                                                               # bottleneck

        # ---------- Encoder ----------
        p1, p2, pl = fold_parity(width1), fold_parity(width2), fold_parity(latent_width)
        self.enc1 = PartialConv2d(input_channel_count, width1, kernel_size=4, stride=2, padding=1, fold_sign=fold_sign,
                                  out_sign=p1)
        self.register_buffer("parity1", p1, persistent=False)
        self.register_buffer("parity2", p2, persistent=False)
        self.register_buffer("parity_latent", pl, persistent=False)
        self.enc2 = PartialConv2d(width1, width2, kernel_size=4, stride=2, padding=1, fold_sign=p1, out_sign=p2)
        # Bottleneck: three 3x3 layers, the receptive field of one 7x7.
        self.enc3a = PartialConv2d(width2, width2, kernel_size=3, stride=1, padding=1, fold_sign=p2, out_sign=p2)
        self.enc3b = PartialConv2d(width2, width2, kernel_size=3, stride=1, padding=1, fold_sign=p2, out_sign=p2)
        self.enc3c = PartialConv2d(width2, latent_width, kernel_size=3, stride=1, padding=1, fold_sign=p2,
                                   out_sign=pl)

        # ---------- Decoder ----------
        # After the first upsample: latent + skip from enc2 (three 3x3 layers, as a 7x7).
        self.dec1a = PartialConv2d(latent_width + width2, width2, kernel_size=3, stride=1, padding=1,
                                   fold_sign=torch.cat([pl, p2]), out_sign=p2)
        self.dec1b = PartialConv2d(width2, width2, kernel_size=3, stride=1, padding=1, fold_sign=p2, out_sign=p2)
        self.dec1c = PartialConv2d(width2, width2, kernel_size=3, stride=1, padding=1, fold_sign=p2, out_sign=p2)

        # After the second upsample: dec1 + skip from enc1.
        self.dec2 = PartialConv2d(width2 + width1, width1, kernel_size=3, stride=1, padding=1,
                                  fold_sign=torch.cat([p2, p1]), out_sign=p1)

        # Full resolution: dec2 upsampled.
        self.dec3 = PartialConv2d(width1, output_channel_count, kernel_size=3, stride=1, padding=1, fold_sign=p1,
                                  out_sign=out_sign)

    @staticmethod
    def block(layers, x, mask):
        """Consecutive 3x3 PartialConv2d layers (padding 1) at one resolution, each followed by fold_gate, padded once:
        x and mask get len(layers) cells of padding (the first layer's fold padding), and each layer convolves without
        padding, computing the next layer's padding cells itself, one ring fewer each time. The same as padding every
        layer: the east-west ghost columns and the cells across the fold are what the layer computes there, because
        every layer keeps each channel's fold parity (PartialConv2d's fold constraint); the cells south of the grid's
        edge are set back to land after each layer, as the zero rows of a layer's own padding are. One padding copy
        instead of three per block."""
        h = len(layers)
        x, mask = layers[0].pad(x, mask, h)
        rows = torch.arange(mask.shape[-2], device=mask.device)
        for layer in layers:
            x, mask = layer.valid(x, mask)
            h -= 1
            if h:
                mask = mask * (rows[: mask.shape[-2]] >= h).to(mask.dtype)[:, None]   # the south padding: land
            x = fold_gate(x)
        return x, mask

    def forward(self, x, mask):
        # The whole network on one batch. Every self.encN / self.decN(...) call runs one PartialConv2d
        # with that layer's own weights and returns (features, mask). Example widths: 8 inputs, width_multiplier 4.
        # ================================ Encoder ================================
        # PartialConv2d.forward, 4x4 stride 2: full -> 1/2 resolution, C_in -> 32 channels.
        x1, mask1 = self.enc1(x, mask)
        x1 = fold_gate(x1)

        # PartialConv2d.forward, 4x4 stride 2: 1/2 -> 1/4 resolution, 32 -> 64 channels.
        x2, mask2 = self.enc2(x1, mask1)
        x2 = fold_gate(x2)

        # Bottleneck, at 1/4 resolution: three 3x3 PartialConv2d layers, fold_gate after each (64 -> 64 -> 64 -> 128).
        latent, latent_mask = self.block((self.enc3a, self.enc3b, self.enc3c), x2, mask2)

        # ================================ Decoder ================================
        # x1 and x2 (the encoder features at 1/2 and 1/4 resolution) are the skip
        # connections: they are joined back in at their own resolution.

        # The bottleneck is already at x2's 1/4 resolution: upsample_on_grid
        # interpolates to x2's grid size, wrapping around in longitude and folding at the north edge.
        y = upsample_on_grid(latent, x2.shape[2:], self.parity_latent)
        y_mask = F.interpolate(latent_mask, size=mask2.shape[2:], mode="nearest")
        y = torch.cat([y, x2], dim=1)                                # skip from enc2: 128 + 64 = 192 channels

        # Three 3x3 PartialConv2d layers at 1/4 resolution, fold_gate after each (192 -> 64 -> 64 -> 64).
        y, y_mask = self.block((self.dec1a, self.dec1b, self.dec1c), y, y_mask)

        # Upsample 1/4 -> 1/2 resolution and join the skip from enc1.
        y = upsample_on_grid(y, x1.shape[2:], self.parity2)
        y_mask = F.interpolate(y_mask, size=mask1.shape[2:], mode="nearest")
        y = torch.cat([y, x1], dim=1)                                # 64 + 32 = 96 channels

        # PartialConv2d.forward, 3x3 at 1/2 resolution.
        y, y_mask = self.dec2(y, y_mask)                             # 96 -> 32
        y = fold_gate(y)

        # Upsample 1/2 -> full resolution (the input's exact size, odd grids included).
        y = upsample_on_grid(y, x.shape[2:], self.parity1)

        # PartialConv2d.forward, 3x3 at full resolution with the original ocean mask:
        # the output, one channel per predicted variable. No ReLU: the change can be negative.
        change, _ = self.dec3(y, mask)                               # 32 -> C_out
        return change


# Backwards-compatible alias for notebooks that used the old misspelling.
LightingWrapper = LightningWrapper
