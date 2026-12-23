"""how often ACCESS-OM2 itself leaves each cell's 1970-2003 range (z, every 5th day) by more than a margin in 2005-2018: would a range penalty tie the emulator to its training years?"""
import os, sys, numpy as np, torch
R = "/scratch/pawsey0364/txs156/OM2-emulator/"; sys.path.insert(0, R + "research/joint_v6"); os.chdir(R + "research/joint_v6"); os.environ["MODE"] = "eval"
import full; nat = full.nat
L = lambda p, **k: torch.load(p, map_location="cpu", weights_only=False, **k)
N = nat.Normalisation(L(nat.NATIVE_CACHE / "normalisation.pt")); u = L(nat.NATIVE_CACHE / "ugrid" / "normalisation_u.pt")
N.state_mean[:, 4:6] = u["state_mean"].double(); N.state_var[:, 4:6] = u["state_var"].double(); N.state_std_floor[4:6] = u["state_std_floor"].double()
day0 = lambda y: int((np.datetime64(f"{y}-01-01") - np.datetime64("1970-01-01")).astype(int))
def zs(y, every):
    D = L(R + f"native/ugrid/trainu_{y}.pt", mmap=True)["daily"]
    for i in range(0, D.shape[0], every):
        m, s = N.state(torch.tensor([(day0(y) + i) * nat.STEPS_PER_DAY + nat.STEPS_PER_DAY // 2 - 1])); yield ((D[i].double() - m[0]) / s[0]).float().numpy()
lo = hi = None
for y in range(1970, 2004):
    for q in zs(y, 5): lo = q if lo is None else np.minimum(lo, q); hi = q if hi is None else np.maximum(hi, q)
names = ["heat", "salt", "SST", "SSS", "u", "v"]; print("cells a day (of 69,809) beyond the cell's 1970-2003 range by more than 0 / 1 / 3 sigma")
for y in range(2004, 2019):
    n = np.zeros((6, 3)); k = 0
    for q in zs(y, 15):
        e = np.maximum(q - hi, lo - q); k += 1
        for j, m in enumerate((0, 1, 3)): n[:, j] += (e > m).sum(1)
    print(y, "; ".join(f"{names[v]} {n[v, 0] / k:.0f}/{n[v, 1] / k:.0f}/{n[v, 2] / k:.0f}" for v in range(6)), flush=True)
