"""v11e pool free runs: the global (area-mean) sea level of the emulator against ACCESS-OM2 on the same dates, for the
longest runs of the latest weights. By construction (v11b on) the emulator's ocean volume changes only by the prescribed
part, the change of eta's fitted mean: its global mean is that mean's area mean, shown too"""
import os, sys, glob, re, numpy as np, torch, netCDF4, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = "/scratch/pawsey0364/txs156/OM2-emulator/"; sys.path.insert(0, R + "research/joint_v11e"); os.chdir(R + "research/joint_v11e"); os.environ["MODE"] = "eval"
import full, fast; nat = full.nat
tm = np.flatnonzero(np.load("vbound/tmask.npy").ravel())
with netCDF4.Dataset(R + "rerun_step/output000/ocean/ocean_grid.nc") as g: area = torch.from_numpy(np.ma.filled(g["area_t"][:], 0).ravel()[tm]).double()
en = fast.EtaNorm("cpu"); P = R + "native/joint_v11e_pool/pool/"
runs = {}
for f in os.listdir(P):
    m = re.match(r"d(\d+)_a(\d+)_e(\d+)_(\d+)(_pre)?\.pt$", f)
    if m: runs.setdefault((int(m.group(3)), int(m.group(4))), []).append((int(m.group(1)), int(m.group(2)), f))
top = max(e for e, _ in runs); pick = sorted([k for k in runs if k[0] >= top - 2], key=lambda k: -max(a for _, a, _ in runs[k]))[:4]
acc_cache = {}
def access(date):
    y = int(str(np.datetime64("1970-01-01") + np.timedelta64(date - 1, "D"))[:4]); k = date - 1 - nat.year_start_step(y) // nat.STEPS_PER_DAY
    if y not in acc_cache: acc_cache[y] = torch.load(nat.NATIVE_CACHE / "ugrid" / f"eta_{y}.pt", weights_only=False, mmap=True)["daily"]
    return float((acc_cache[y][k].double() * area).sum() / area.sum())
fig, axes = plt.subplots(len(pick), 1, figsize=(9, 2.6 * len(pick)), constrained_layout=True, squeeze=False)
for ax, k in zip(axes[:, 0], pick):
    st = sorted(runs[k], key=lambda t: t[1]); ages, emu, acc, fit = [], [], [], []
    for date, age, f in st:
        q = torch.load(P + f, map_location="cpu", weights_only=False)
        z = q["eta2"][0, 1].float().flatten()[tm].double(); step = torch.tensor([date * nat.STEPS_PER_DAY - 1])
        m, s = en.stats(step); e = z * s[0] + m[0]
        ages.append(age); emu.append(float((e * area).sum() / area.sum())); acc.append(access(date - 1)); fit.append(float((m[0] * area).sum() / area.sum()))
    ax.plot(ages, np.array(acc) * 100, "k-o", ms=3, label="ACCESS-OM2 (daily mean, same dates)")
    ax.plot(ages, np.array(emu) * 100, "-o", color="#c0392b", ms=3, label="emulator (last step of the day)")
    ax.plot(ages, np.array(fit) * 100, "--", color="#7f8c8d", label="eta's fitted mean (what the volume follows)")
    when = str(np.datetime64("1970-01-01") + np.timedelta64(st[0][0] - st[0][1] - 1, "D"))
    ax.set_title(f"epoch {k[0]} weights, run {k[1]} from {when}: global mean sea level", fontsize=9); ax.set_xlabel("day of the run"); ax.set_ylabel("cm"); ax.grid(alpha=.3)
    print(k, "max |emulator - ACCESS| cm", float(np.max(np.abs(np.array(emu) - np.array(acc)))) * 100, "max |emulator - fitted| cm", float(np.max(np.abs(np.array(emu) - np.array(fit)))) * 100, flush=True)
axes[0, 0].legend(fontsize=8)
out = R + "research/joint/figs/sealevel_v11e.png"; fig.savefig(out, dpi=110); print(out)
