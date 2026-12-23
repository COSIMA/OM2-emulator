"""checks of unet.py on CPU: the fold, the ghost rows' reach, longitude, the top row's corners, 2-cell stripes, gradients"""
import numpy as np, torch
import unet as M
torch.manual_seed(0)
tm = torch.from_numpy(np.load("vbound/tmask.npy").astype("float32")); H, W = tm.shape
CORNER, VECTOR = (4, 5, 10, 11, 14, 15), (4, 5, 10, 11, 14, 15)
net = M.ForwardUNet(23, 9, (H, W), CORNER, VECTOR, (4, 5)).eval()
torch.nn.init.normal_(net.out.conv.weight, std=.05)
print("weights", sum(p.numel() for p in net.parameters()))
x = torch.randn(1, 23, H, W) * tm
ok = lambda name, v, tol=1e-5: print(("PASS" if v <= tol else "FAIL"), name, f"{v:.2g}")
with torch.no_grad():
    o = torch.tensor([[0, 0]]); y = net(x, tm, o); rms = float((y * tm).pow(2).mean().sqrt())
    # shifts put every cell back where it was
    a, m = net.grid(x, tm, torch.tensor([[3, 2]])); ok("shift there and back (interior)", float((torch.roll(a, (-3, -2), (-2, -1))[:, :, :H] - x).abs().max()))
    # ghosts: the fold's far side
    a, m = net.grid(x, tm, o); i = 100
    ok("ghost centre = (299, 359-i)", float((a[0, 2, 300, i] - x[0, 2, 299, 359 - i]).abs())); ok("ghost corner = -(298, 358-i)", float((a[0, 4, 300, i] + x[0, 4, 298, 358 - i]).abs()))
    # reach: the padded grid's last rows do not matter
    g = M.GHOST; worst = 0
    for s in ((0, 0), (3, 1)):
        so = torch.tensor([s]); big = M.GHOST
        y1 = net(x, tm, so); M.GHOST = big + 16; y2 = net(x, tm, so); M.GHOST = big; worst = max(worst, float(((y1 - y2) * tm).abs().max()) / rms)
    ok("more ghost rows change nothing", worst)
    # longitude: rolling by whole blocks, below the fold's reach
    r = torch.roll(net(torch.roll(x, 4, -1), torch.roll(tm, 4, -1), o), -4, -1); ok("roll by 4 in i", float(((r - y) * tm)[:, :, :240].abs().max()) / rms, 1e-4)
    # an offset is the same as moving the ocean
    r = torch.roll(net(torch.roll(x, 1, -1), torch.roll(tm, 1, -1), o), -1, -1); ok("offset i=1 = ocean moved by 1", float(((r - net(x, tm, torch.tensor([[0, 1]]))) * tm)[:, :, :240].abs().max()) / rms, 1e-4)
    t = y[0, 4, -1]; ok("top-row corners opposite at 358-i", float((t + t[(358 - torch.arange(W)) % W]).abs().max()))
    ok("finite", float((~torch.isfinite(y)).sum()))
# can it remove a 2-cell stripe? one layer path: fit du = -stripe for random amplitude fields, 60 updates
net = M.ForwardUNet(23, 9, (H, W), CORNER, VECTOR, (4, 5), full=16, width=16); opt = torch.optim.Adam(net.parameters(), 3e-3)
J, I = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
for k in range(80):
    coarse = torch.nn.functional.interpolate(torch.randn(1, 2, 15, 18), (H, W), mode="bicubic")
    st = coarse[:, 0] * (1. - 2 * (J % 2)) + coarse[:, 1] * (1. - 2 * (I % 2)); x = torch.zeros(1, 23, H, W); x[:, 4] = st * tm
    y = net(x, tm, net.grid.offsets(1, "cpu")); l = ((y[:, 4] + x[:, 4])[:, :299] * tm[:299]).pow(2).mean() / x[:, 4].pow(2).mean(); opt.zero_grad(); l.backward(); opt.step()
print(("PASS" if l < .3 else "FAIL"), f"learns to remove 2-cell stripes: {float(l):.3f} of their variance left after 80 updates")
