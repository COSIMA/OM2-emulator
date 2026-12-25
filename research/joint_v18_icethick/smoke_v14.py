"""v14 on CPU (2026-12-21): MOM's sea-level smoothing: how a 3 m bump in the cells that failed decays, the volume, a day's rollout with and without it, a training window's gradient"""
import os, sys, time, numpy as np, torch
torch.Tensor.pin_memory = lambda self, *a, **k: self
import full, fast; from full import T, nat, npl; from pathlib import Path
npl.WEATHER_PATH = Path("/scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt"); dev = torch.device("cpu"); torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
class Loader:
    def __init__(self, data, tables): self.data, self.tables, self.device = data, tables, dev
    def request(self, days): self.days = torch.as_tensor(days)
    def get(self): return T.JointLoader.finish(self, self.data.day_host(self.days))
t0 = time.time(); grid, norm, step, ice, joint, losses, mask, area = full.build(dev); joint.core = joint._core; c = step.coupler
A = c.cell_area.double(); CASE, WIN = sys.argv[1], len(sys.argv) > 2
if CASE[:2] == "on" and CASE[2:]: fast.ICE_LAYER = float(CASE[2:])
s = torch.load("/scratch/pawsey0364/txs156/OM2-emulator/native/joint_v12_pool/snapshots/epoch_014.pt", map_location="cpu", weights_only=False)
if os.environ.get("FRESH") != "1": step.network.load_state_dict(s["network"]); ice.unet.load_state_dict(s["ice"])
day = full.day_of("1995-03-01"); data = full.Data(range(1995, 1996), grid, norm, dev); d = torch.tensor([day]); tables = npl.GridTables(grid, dev)
sm, ss = norm.state(torch.tensor([day * 16 + 15])); acc = data.day_z(d)[0].double() * ss[0] + sm[0]; em, es = joint.eta_norm.stats(torch.tensor([day * 16 + 15])); wet = joint.umask > 0
if CASE == "off": joint.baro.share.zero_()
if CASE == "off": joint.baro.um.zero_(); joint.baro.c2.zero_()
if CASE == "norub": joint.ice_at_corner = lambda x: c.at_ocean(x.new_zeros(len(x), 1, *grid.mask.shape))[:, 0].double()
if CASE == "nowater":
    core0 = joint.core
    def core(*a): o = list(core0(*a)); o[0] = torch.cat([o[0][:, :6], (o[0][:, 6:7].double() - c.to_grid((o[7] / joint.eta_norm.stats(a[14])[1])[:, None])).to(o[0].dtype)], 1); o[7] = o[7] * 0; return o
    joint.core = core
if CASE != "grad" and not WIN:
    torch.manual_seed(0); joint.carry = carry = None; joint.fast = data.fast_start(d, dev)
    if CASE == "off": joint.fast = tuple(x * 0 for x in joint.fast)
    last2 = data.true_start(d, c.to_grid).last2; l2, fr, pa = data.ice_start(d, dev); ip, ic = l2[:, :18], l2[:, 18:]; eta2 = data.eta_start(d, c.to_grid)
    es0, em0 = [x[0] for x in joint.eta_norm.stats(torch.tensor([day * 16 - 1]))][::-1]; x0 = c.at_ocean(eta2[:, 1:2]).double()[0, 0] * es0 + em0; ay = torch.load(nat.NATIVE_CACHE / "ugrid" / "eta_1995.pt", weights_only=False, mmap=True)["daily"]
    ld = Loader(data, tables)
    for D in range(3):
        ld.request(d + D); di = ld.get(); e7 = 0; t1 = time.time()
        with torch.no_grad():
            for q in range(16):
                p, inew, pa, _, fr = joint(last2, eta2, ip, ic, pa, fr, npl.step_inputs(di, q), carry); carry = joint.carry
                last2 = torch.cat([last2[:, 6:], p[:, :6].float()], 1); eta2 = torch.cat([eta2[:, 1:], p[:, 6:7].float()], 1); ip, ic = ic, inew; em, es = joint.eta_norm.stats(torch.tensor([(day + D) * 16 + q])); x = c.at_ocean(p[:, 6:7].float())[0, 0].double() * es[0] + em[0]; e7 = e7 + x / 16
        de = e7 - ay[day + D - nat.year_start_step(1995) // 16].double(); sh = joint.ht < 200; r = lambda k: float(de[k].pow(2).mean().sqrt()) * 100
        print(f"SMOKE {CASE} day {D + 1}: finite {bool(torch.isfinite(p).all())}; sea level error {r(joint.ht > 0):.2f} cm, shelves {r(sh):.2f}, deep {r(joint.ht > 1000):.2f}; mean sea level's change beyond the fitted one {float(((x - em[0] - x0 + em0) * A).sum() / A.sum()) * 1000:+.4f} mm; {time.time() - t1:.0f} s", flush=True)
    sys.exit()
if WIN:
    import types
    f0 = data.fast_start
    if CASE == "off": data.fast_start = lambda *a: tuple(x * 0 for x in f0(*a))
    keep = {}; fld = losses[0]
    def field(**k): keep["p"], keep["t"] = k["pred_t"].detach(), k["target_t"]; return fld(**k)
    parts = []; torch.manual_seed(0); losses = (field, losses[1])
    with torch.no_grad(): fast.window(joint, data, Loader(data, tables), d.repeat_interleave(T.MEMBERS), 1, set(), losses, mask, area, dev, T.MEMBERS, parts_out=parts)
    print(f"SMOKE window {CASE}: ocean crps, wavelet, global spectral, ice crps, wavelet, spectral, large, cells: " + " ".join(f"{float(x):.4f}" for x in parts[0]), flush=True)
    p, t = keep["p"].double(), keep["t"].double(); m = mask.view(*p.shape[-2:]).double()
    if CASE == "on50":
        es7 = c.to_grid(joint.eta_norm.stats(torch.tensor([day * 16 + 8]))[1][:, None])[0, 0]; H7 = c.to_grid(joint.ht[None, None])[0, 0]; la = torch.as_tensor(np.asarray(grid.latitude)).view(-1, 1).expand_as(H7)
        wetn = m * torch.roll(m, 1, 0) * torch.roll(m, -1, 0) * torch.roll(m, 1, 1) * torch.roll(m, -1, 1); wetn[0] = 0; wetn[-1] = 0
        hp = lambda x: x - 0.25 * (torch.roll(x, 1, 0) + torch.roll(x, -1, 0) + torch.roll(x, 1, 1) + torch.roll(x, -1, 1))
        bh = data.fast_start(d + 1, dev)[0][0]; ee, tt = p[0, 6] * es7, t[0, 6] * es7
        for nm, k in (("all", H7 > 0), ("< 200 m", H7 < 200), ("200-1000 m", (H7 >= 200) & (H7 < 1000)), ("1000-4000 m", (H7 >= 1000) & (H7 < 4000)), ("> 4000 m", H7 >= 4000), ("tropics", la.abs() < 20), ("20-50", (la.abs() >= 20) & (la.abs() < 50)), ("> 50 deg", la.abs() >= 50)):
            k = k & (wetn > 0); r = lambda x: float(hp(x)[k].pow(2).mean().sqrt()) * 100; print(f"SMOKE NOISE {nm}: emulator {r(ee):.3f} cm, ACCESS {r(tt):.3f}, starting states' fast part {r(bh):.3f}, usual size {float(es7[k].mean()) * 100:.2f}", flush=True)
        q = (hp(ee) / es7.clamp_min(1e-6) * (wetn > 0)).abs().flatten().topk(8); print("SMOKE NOISE worst cells (z):", [(divmod(int(i), W_), round(float(x), 1), round(float(H7.flatten()[i]))) for x, i in zip(q.values, q.indices) for W_ in (360,)])
    for v, n in enumerate("heat salt SST SSS u v eta".split()):
        a, b = p[:, v] * m, t[:, v] * m; ck = lambda x: ((x - 0.25 * (torch.roll(x, 1, 1) + torch.roll(x, -1, 1) + torch.roll(x, 1, 2) + torch.roll(x, -1, 2))) * m)[:, 1:-1].pow(2).mean().sqrt()
        crps = float(fld(pred_t=keep["p"][:, v:v + 1], target_t=keep["t"][:, v:v + 1], mask=mask, area=area, n_members=T.MEMBERS))
        print(f"SMOKE window {CASE} {n}: crps {crps:.4f}, rms error {float((a - b).pow(2).mean().sqrt()):.4f}, cell-to-cell noise {float(ck(a)):.4f} (ACCESS {float(ck(b)):.4f})", flush=True)
    sys.exit()
out = fast.window(joint, data, Loader(data, tables), d.repeat_interleave(T.MEMBERS), 1, {0}, losses, mask, area, dev, T.MEMBERS, backward=lambda l: l.backward(), parts_out=[])
gn = sum(float(p.grad.norm() ** 2) for p in step.network.parameters() if p.grad is not None) ** .5
print(f"SMOKE window: loss {float(out[0]):.4f}, ocean gradient {gn:.3g}, finite {all(torch.isfinite(p.grad).all() for p in step.network.parameters() if p.grad is not None)}; {time.time() - t0:.0f} s")
