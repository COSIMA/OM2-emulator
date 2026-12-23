"""Does joint_u3's ocean UNet still respond to its input? Smooth random inputs (std 1), output spread and layer activity."""
import sys, torch, torch.nn.functional as F
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Emulator.om2_model_utils import UNet
R = "native/"
torch.manual_seed(0)
def smooth(c): return (lambda z: (z - z.mean((2,3),keepdim=True)) / z.std((2,3),keepdim=True))(F.interpolate(torch.randn(1, c, 20, 24), (300, 360), mode="bicubic"))
mask = torch.ones(1, 1, 300, 360)
u3 = torch.load(R + "joint_u3/best.pt", map_location="cpu", weights_only=False); a1 = torch.load(R + "joint_aug1/best.pt", map_location="cpu", weights_only=False)
def run(name, sd):
    pre = "tendency_network.unet." if any(k.startswith("tend") for k in sd) else "unet."
    sd = {k[len(pre):]: v for k, v in sd.items()}
    w = sd["enc1.conv.weight"]; o = sd["dec3.conv.weight"].shape[0]
    net = UNet(input_channel_count=w.shape[1], output_channel_count=o, width_channel_count=16, width_multiplier=w.shape[0] // 16)
    nets = [("random init", net)]
    import copy; t = copy.deepcopy(net); print(name, t.load_state_dict(sd, strict=False)); nets.append((name, t))
    x = smooth(w.shape[1])
    for nm, n in nets:
        acts = {}
        hs = []
        for q, m in n.named_modules():
            if hasattr(m, "conv") and hasattr(m, "valid"):
                def mk(q, f):
                    def g(*a, **k):
                        r = f(*a, **k); acts[q] = r[0].detach(); return r
                    return g
                m.valid = mk(q, m.valid)
        with torch.no_grad(): y = n(x, mask); y2 = n(smooth(w.shape[1]), mask)
        if not isinstance(y, torch.Tensor): y, y2 = y[0], y2[0]
        print(" ", nm, "output mean", y.mean((0,2,3))[:9].numpy().round(4), "\n     spread", y.std((0,2,3))[:9].numpy().round(4), "change for new input", float((y - y2).std()))
        for q, v in acts.items():
            e = v[:, :v.shape[1] - v.shape[1] // 2]
            print(f"     {q}: rms {v.pow(2).mean().sqrt():.3g}, even units never on {(e.amax((0,2,3)) <= 0).float().mean():.2f}")
with torch.no_grad():
    run("u3 ocean", u3["network"]); run("aug1 ocean", a1["network"]); run("u3 ice", u3["ice"])
