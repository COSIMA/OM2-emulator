"""Do the ocean UNet's strides (2 x 2) imprint on its answer? epoch 24, CPU, one step's network output.
1 shift: the whole input (and mask) moved s cells along i, the answer moved back; a shift-blind network gives the same. s=4: control (~0).
2 stripes: du = eps cos(2 pi (i or j)/L + phase) added to u (v) at all 4 time inputs: the projection of the change of u (v) on the stripe,
  per step (negative: damped), by phase (a spread between phases = the stride), near land and away."""
import sys, numpy as np, torch
from scipy.ndimage import distance_transform_cdt
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat, native_pool as npl
from Emulator import UNet
R = "/scratch/pawsey0364/txs156/OM2-emulator/"
tm = np.load(R + "research/joint/vbound/tmask.npy").astype(bool); c = torch.from_numpy(np.flatnonzero(tm.ravel()))
mask = torch.from_numpy(tm.astype("float32"))[None, None]
dist = distance_transform_cdt(np.concatenate([tm, tm, tm], 1), "chessboard")[:, 360:720]
rows = np.zeros_like(tm); rows[12:235] = True
nd = torch.load(nat.NATIVE_CACHE / "normalisation.pt", weights_only=False); u = torch.load(nat.NATIVE_CACHE / "ugrid" / "normalisation_u.pt", weights_only=False)
n = nat.Normalisation(nd)
with torch.no_grad():
    n.state_mean[:, 4:6] = u["state_mean"].double(); n.state_var[:, 4:6] = u["state_var"].double(); n.state_std_floor[4:6] = u["state_std_floor"].double()
    n.tendency_std[4:6] = u["tendency_std"].double()
ts = n.tendency_std.float()
w = torch.load(R + "native/joint_v4_free_epoch_024/best.pt", map_location="cpu", weights_only=False)["network"]
net = UNet(input_channel_count=35, output_channel_count=9, width_multiplier=npl.WIDTH_MULTIPLIER, width_channel_count=16,
           vector_inputs=nat.NETWORK_VECTOR_INPUTS, vector_outputs=nat.NETWORK_VECTOR_OUTPUTS).eval()
print(net.load_state_dict({k.replace("tendency_network.unet.", ""): v for k, v in w.items() if k.startswith("tendency_network.unet.")}, strict=False))
m = dict(torch.load(R + "native/joint_v4_free_epoch_024/free_test.pt", weights_only=False, mmap=True)["monthly"])
def base(t, s):
    day = int((np.datetime64(t + "-15") - np.datetime64(f"{nat.FIRST_YEAR}-01-01")).astype(int)); mean, std = n.state(torch.tensor([day * nat.STEPS_PER_DAY]))
    z = ((m[t][s:s + 6].double() - mean[0]) / std[0]).float(); g = torch.zeros(6, 108000); g[:, c] = z
    x = torch.zeros(1, 35, 300, 360); x[:, :24] = g.view(1, 6, 300, 360).repeat(1, 4, 1, 1); return x
names = ["heat east", "salt east", "SST", "SSS", "u", "v", "heat north", "salt north", "eta"]
bands = [(1, 2), (3, 4), (5, 8), (9, 16), (17, 999)]
with torch.no_grad():
    for lab, t, s in (("ACCESS state 2006-01", "2006-01", 12), ("emulator state 2006-01", "2006-01", 0)):
        x = base(t, s); y0 = net(x, mask) * mask
        print("== shift test,", lab, ": rms(change of answer) / rms(answer), by cells from land")
        for sh in (1, 2, 3, 4):
            y = torch.roll(net(torch.roll(x, sh, -1), torch.roll(mask, sh, -1)), -sh, -1) * mask
            for k in ((4, 5, 0, 6) if sh != 4 else (4,)):
                d, a = (y - y0)[0, k].numpy(), y0[0, k].numpy()
                print(f"  shift {sh} {names[k]:10s} " + " ".join(f"{p}-{q}:{np.sqrt((d[g]**2).mean() / (a[g]**2).mean()):.2f}" for p, q in bands for g in [(dist >= p) & (dist <= q) & rows]))
    x = base("2006-01", 12); y0 = net(x, mask); J, I = torch.meshgrid(torch.arange(300.), torch.arange(360.), indexing="ij"); eps = .05
    print("== stripe test: growth per DAY (16 steps) of a stripe in the current, network only; mean over phases [min, max over phases]")
    for k in (4, 5):
        for ax, X in (("i", I), ("j", J)):
            for L in (2, 3, 4, 5, 6, 8, 10, 12, 20):
                r = {"coast": [], "open": []}
                for ph in ((0., np.pi / 4) if L == 2 else np.arange(4) * np.pi / 4):
                    st = torch.cos(2 * np.pi * X / L + ph) * mask[0, 0]; xx = x.clone()
                    xx[0, [k, k + 6, k + 12, k + 18]] += eps * st
                    d = ((net(xx, mask) - y0)[0, k] * ts[k] / eps).numpy(); sn = st.numpy()
                    for nm, g in (("coast", (dist <= 4) & tm & rows), ("open", (dist > 8) & rows)): r[nm].append(16 * (d[g] * sn[g]).sum() / (sn[g] ** 2).sum())
                print(f"  {names[k]} stripe along {ax} width {L:2d}: " + " | ".join(f"{nm} {np.mean(v):+.3f} [{min(v):+.3f}, {max(v):+.3f}]" for nm, v in r.items()))
