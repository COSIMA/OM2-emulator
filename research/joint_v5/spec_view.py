"""what the two spectral losses see of the free run's small-scale noise: band energies emulator / ACCESS, the term's size, and where the noise is"""
import numpy as np, torch
torch.Tensor.pin_memory = lambda self, *a, **k: self
import full; from full import T, nat, npl, icep, fast; from pathlib import Path
npl.WEATHER_PATH = Path("/scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt"); dev = torch.device("cpu")
grid, norm, step, ice, joint, losses, mask, area = full.build(dev); c = joint.step.coupler; field, (w, si, sj) = losses; names = ["heat", "salt", "SST", "SSS", "u", "v"]; D = T.ROOT / "native/joint_v5_free_epoch_022r"
M = dict(torch.load(D / "free_test.pt", weights_only=False)["monthly"]); diag = [d for d in torch.load(D / "diag_test.pt", weights_only=False) if d["day"] == 510][0]
dy = torch.load(T.ROOT / "native/train_2006.pt", weights_only=False, mmap=True)["daily"][175].double()
cases = {"Feb 2005 (month 1)": (M["2005-02"][:6].double(), M["2005-02"][12:18].double(), "2005-02-15"), "Mar 2005 (month 2)": (M["2005-03"][:6].double(), M["2005-03"][12:18].double(), "2005-03-15"), "Apr 2006 (month 15)": (M["2006-04"][:6].double(), M["2006-04"][12:18].double(), "2006-04-15"), "day 510": (diag["oc"].double()[:6], dy, "2006-06-25")}
m = np.asarray(mask.cpu()).reshape(300, 360) > 0; cells = grid.ocean_cells; J, I = cells // 360, cells % 360
def grid2(z): g = torch.zeros(6, 108000); g[:, torch.from_numpy(np.asarray(cells))] = z.float(); return g.view(1, 6, 300, 360)
def hi(f):      # 2-3 cell part along j and along i: the field minus its 1-2-1 mean, where all three are ocean
    f = f[0].numpy(); o = {}
    for ax, nm in ((1, "j"), (2, "i")):
        u, d = np.roll(f, 1, ax), np.roll(f, -1, ax); ok = m & np.roll(m, 1, ax - 1) & np.roll(m, -1, ax - 1)
        if ax == 1: ok[[0, -1]] = False
        o[nm] = ((f - 0.25 * (u + 2 * f + d)), ok)
    return o
lon, lat = None, None
box = {"Arctic (rows 260+)": lambda j, i: j >= 260, "North Atlantic 45-65N, 50-10W": lambda j, i: (j >= 205) & (j < 260) & (i >= 230) & (i < 272), "rest": None}
for nm, (e, a, t) in cases.items():
    s = torch.tensor([full.day_of(t) * 16]); mu, sd = (x[0].double() for x in norm.state(s)); ze, za = grid2((e - mu) / sd), grid2((a - mu) / sd)
    li = [float(si(pred_t=ze[:, v:v + 1], target_t=za[:, v:v + 1], mask=mask)) for v in range(6)]
    lj = []
    for v in range(6):
        p = torch.zeros_like(ze); q = torch.zeros_like(za); L1 = fast.spectral_loss_j(300, 360, (0,) if v in (4, 5) else (), full_bands := __import__("Emulator.om2_loss_functions", fromlist=["x"]).SPECTRAL_BANDS_PER_DECADE); lj.append(float(L1(ze[:, v:v + 1], za[:, v:v + 1], mask)))
    f0 = float(field(pred_t=ze, target_t=za, mask=mask, area=area, n_members=1)); print(f"\n{nm}: field term (MSE) {f0:.3f}; spectral term x weight {w * 0.5 * (np.mean(li) + np.mean(lj)):.3f} (weight {w})")
    print("   along i by variable:", " ".join(f"{n} {x:.3f}" for n, x in zip(names, li)), "| along j:", " ".join(f"{n} {x:.3f}" for n, x in zip(names, lj)))
    # energy ratio by wavenumber over all the lines, masked zeros as the loss has them
    for ax, lab in ((-1, "i"), (-2, "j")):
        P = [torch.fft.rfft((z * mask.cpu().view(1, 1, 300, 360).float()).movedim(ax, -1), dim=-1).abs().square().sum((0, 2)).numpy() for z in (ze, za)]; n = 360 if ax == -1 else 300; wl = n / np.maximum(np.arange(P[0].shape[1]), 1e-9); out = []
        for lo, up in ((2, 2.5), (2.5, 4), (4, 8)):
            q = (wl >= lo - 1e-6) & (wl < up); out.append(f"{lo}-{up} cells: " + " ".join(f"{names[v]} {P[0][v, q].sum() / P[1][v, q].sum():.2f}" for v in (0, 2, 4, 5)))
        print(f"   energy emulator/ACCESS along {lab}:", " | ".join(out))
    he, ha = hi(ze), hi(za)
    for ax in "ij":
        row = []
        for bn, fb in box.items():
            jj, ii = np.mgrid[:300, :360]; sel = fb(jj, ii) if fb else ~(box["Arctic (rows 260+)"](jj, ii) | box["North Atlantic 45-65N, 50-10W"](jj, ii)); ok = he[ax][1] & sel
            row.append(f"{bn}: " + " ".join(f"{names[v]} {(he[ax][0][v][ok] ** 2).mean() / (ha[ax][0][v][ok] ** 2).mean():.1f}x" for v in (0, 4, 5)))
        print(f"   2-3 cell variance inside the ocean only, along {ax}, emulator/ACCESS:", " | ".join(row))
