import sys, importlib.util, torch
spec = importlib.util.spec_from_file_location("m", f"{sys.argv[1]}/new/om2_model_utils.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
torch.manual_seed(0)
h, w = 64, 32
unet = m.UNet(input_channel_count=3, output_channel_count=2).eval()
with torch.no_grad():
    for layer in unet.modules():
        if isinstance(layer, m.PartialConv2d):
            k = layer.conv.weight
            k.copy_((k + k.flip(-2, -1)) / 2)
x = torch.randn(1, 3, h, w); mask = (torch.rand(1, 1, h, w) > 0.3).float()
f = lambda t: torch.cat([t, torch.flip(t, dims=(-2, -1))], dim=-2)
with torch.no_grad():
    out = unet(x, mask); out2 = unet(f(x), f(mask))
d = (out[..., -4:, :] - out2[..., h - 4:h, :]).abs()
print("symmetric kernels: max diff top 4 rows", float(d.max()), "scale", float(out.abs().mean()))
torch.testing.assert_close(out[..., -4:, :], out2[..., h - 4:h, :], rtol=1e-4, atol=1e-5); print("assert_close passes")
