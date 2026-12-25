"""v20 full (2026-12-24): what ACCESS-OM2's replayed residual ('rest') holds, per channel, 1985, every 32nd step"""
import torch
U = "/scratch/pawsey0364/txs156/OM2-emulator"
j = torch.load(f"{U}/ice/joint3_1985.pt", weights_only=False, mmap=True)
h = torch.load(f"{U}/native/ugrid/rest_heat_v4_1985.pt", weights_only=False, mmap=True)
t = torch.load(f"{U}/native/ugrid/rest_tau_u_1985.pt", weights_only=False, mmap=True)
print("joint3u keys", list(j.keys())[:30]); print("heat keys", list(h.keys())); print("tau keys", list(t.keys()))
k = slice(0, None, 32)
r = j["rest_noice"][k].double(); rh = h["rest_heat"][k].double(); nonpme = h["nonpme"][k].double(); rt = t["rest_tau"][k].double()
def st(n, x): print(f"{n:22s} mean {x.mean():+.4e} rms {x.pow(2).mean().sqrt():.4e} p99|x| {x.abs().flatten().kthvalue(int(0.99*x.numel()))[0]:.4e}")
for i, n in enumerate(["heat(noice)", "freshwater", "taux", "tauy", "salt"]): st("rest_noice " + n, r[:, i])
st("rest_heat_v4", rh); st("nonpme (runoff)", nonpme)
for i in range(rt.shape[1]): st(f"rest_tau[{i}]", rt[:, i])
fw = r[:, 1]; d = fw - nonpme
st("freshwater - nonpme", d)
c = ((fw - fw.mean()) * (nonpme - nonpme.mean())).mean() / (fw.std() * nonpme.std()); print(f"corr(freshwater rest, nonpme) {c:.3f}")
riv = nonpme.mean(0) > 5e-4
print("river cells", int(riv.sum()), "of", riv.numel())
st("rest_heat_v4 rivers", rh[:, riv]); st("rest_heat_v4 elsewhere", rh[:, ~riv])
st("rest_noice salt rivers", r[:, 4][:, riv]); st("rest_noice salt elsewhere", r[:, 4][:, ~riv])
x = nonpme[:, riv].flatten(); y = rh[:, riv].flatten()
b = (x * y).sum() / (x * x).sum(); print(f"rest_heat ~ b * nonpme at rivers: b {b:.4e} J/kg (cp0 T: b/3992 = {b/3992:.2f} C)")
st("rest_heat rivers - b nonpme", (y - b * x))
