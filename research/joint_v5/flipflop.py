"""does v5 (epoch 22) flip from step to step, or day to day? 30 days from ACCESS-OM2's 1 Feb 2005"""
import numpy as np, torch
torch.Tensor.pin_memory = lambda self, *a, **k: self
import full; from full import T, nat, npl, fast; from pathlib import Path
npl.WEATHER_PATH = Path("/scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt"); dev = torch.device("cpu"); torch.manual_seed(0)
grid, norm, step, ice, joint, losses, mask, area = full.build(dev); joint.core = joint._core; c = joint.step.coupler
class L:
    device = dev; tables = npl.GridTables(grid, dev)
    def __init__(self, d): self.data = d
    def get(self, d): return T.JointLoader.finish(self, self.data.day_host(d))
s = torch.load(T.ROOT / "native/joint_v5/snapshots/epoch_022.pt", map_location="cpu", weights_only=False); step.network.load_state_dict(s["network"]); ice.unet.load_state_dict(s["ice"])
data = full.Data(range(2005, 2006), grid, norm, dev); loader = L(data); d0 = full.day_of("2005-02-01"); d = torch.tensor([d0])
last2 = data.true_start(d, c.to_grid).last2; l2, fr, parts = data.ice_start(d, dev); eta2 = data.eta_start(d, c.to_grid); ip, ic = l2[:, :18], l2[:, 18:]; carry = None
m = np.asarray(mask.cpu()).reshape(300, 360) > 0; nm = ["heat", "salt", "SST", "SSS", "u", "v"]; inner = m & np.roll(m, 1, 0) & np.roll(m, -1, 0); inner[[0, -1]] = False
def fine(f): return (f - 0.25 * (np.roll(f, 1, -2) + 2 * f + np.roll(f, -1, -2)))[..., inner]     # the 2-3 cell part along j
whole = lambda f: f[..., m]; rms = lambda x: np.sqrt((x.astype(float) ** 2).mean(-1)); steps, days, tdays, ends, tends = [], [], [], [], []
with torch.no_grad():
    for n in range(30):
        di = loader.get(d + n); S = []
        for k in range(16):
            inp = npl.step_inputs(di, k); pred, inew, parts, _, fr = joint(last2, eta2, ip, ic, parts, fr, inp, carry); carry = joint.carry
            last2 = torch.cat([last2[:, 6:], pred[:, :6].float()], 1); eta2 = torch.cat([eta2[:, 1:], pred[:, 6:7].float()], 1); ip, ic = ic, inew; S.append(pred[0, :6].float().numpy().copy())
        S = np.stack(S); steps.append(S); days.append(S.mean(0)); t = data.true_start(d + n + 1, c.to_grid).last2[0].float().numpy(); tends.append(t.reshape(2, 6, 300, 360)); ends.append(S[-2:]); tdays.append(c.to_grid(data.day_z(d + n).float())[0].numpy())
days, tdays = np.stack(days), np.stack(tdays)
for lab, g in (("2-3 cell part", fine), ("whole field", whole)):
    print("\n" + lab)
    for a, b in ((0, 2), (13, 15), (27, 29)):
        x = np.concatenate(steps[a:b + 1]); flip = (x[:-2] - 2 * x[1:-1] + x[2:]) / 4; fl = rms(g(flip)).mean(0); lev = rms(g(x)).mean(0); sg = np.stack([g(flip[i]) * g(flip[i + 1]) for i in range(len(flip) - 1)]).mean((0, 2)) / (fl ** 2)
        print(f"  steps of days {a + 1}-{b + 1}: step-to-step flip size as a share of the field's size:", " ".join(f"{q} {f / l:.3f}" for q, f, l in zip(nm, fl, lev)), "| flips again next step (-1 = always):", " ".join(f"{q} {z:+.2f}" for q, z in zip(nm, sg)))
        e = np.stack(ends[a:b + 1]); t = np.stack(tends[a:b + 1]); print("     change over the day's last step, emulator / ACCESS:", " ".join(f"{q} {v:.2f}" for q, v in zip(nm, rms(g(e[:, 1] - e[:, 0])).mean(0) / rms(g(t[:, 1] - t[:, 0])).mean(0))))
    for a, b in ((0, 10), (10, 20), (20, 30)):
        row = []
        for X in (days, tdays):
            x = X[a:b]; r = np.stack([(g(x[i]) * g(x[i + 1])).mean(-1) / (rms(g(x[i])) * rms(g(x[i + 1]))) for i in range(len(x) - 1)]).mean(0); fl = rms(g((x[:-2] - 2 * x[1:-1] + x[2:]) / 4)).mean(0); row.append((r, fl))
        print(f"  daily means, days {a + 1}-{b}: correlation with the next day, emulator (ACCESS):", " ".join(f"{q} {u:+.2f} ({v:+.2f})" for q, u, v in zip(nm, row[0][0], row[1][0])), "| day-to-day flip size, emulator / ACCESS:", " ".join(f"{q} {u / v:.2f}" for q, u, v in zip(nm, row[0][1], row[1][1])))
