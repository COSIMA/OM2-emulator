import torch, os, re, numpy as np
R = "/scratch/pawsey0364/txs156/OM2-emulator/native/"
for run in ("joint_v14_long", "joint_v15b_long"):
    fs = sorted((int(re.search(r"_a(\d+)_", f)[1]), f) for f in os.listdir(R + run + "/pool") if re.search(r"_a\d+_e14_1\.pt$", f))
    for a, f in fs[:4]:
        s = torch.load(R + run + "/pool/" + f, map_location="cpu", weights_only=False); x = s["last2"][0, 6:].double(); b = s["fast"]
        print("EARLY", run, "day", a, f, "rms z heat salt SST SSS u v", [round(float(v.pow(2).mean().sqrt()), 3) for v in x], "eta", round(float(s["eta2"][0, 1].double().pow(2).mean().sqrt()), 3), "fast", [f"{float(t.double().pow(2).mean().sqrt()):.3g}" for t in b], "ice", round(float(s["ice_cur"][0, :5].sum(0).mean()), 4), "frazil", f"{float(s['frazil'].double().abs().max()):.3g}")
        rows = x[0].abs().amax(1); bad = (x[0].abs() > 10); print("   cells z heat > 10 by row block", [int(bad[i:i + 30].sum()) for i in range(0, 300, 30)], "by column block", [int(bad[:, i:i + 40].sum()) for i in range(0, 360, 40)])
