"""What makes the network cool the drifted SST: from the bounded free run's state (START, default state_test_2550.pt),
DAYS days of the drifted run (row 0, advanced), and each step the network's SST/SSS tendency (fast._ocean's diag
"network" term) for variants of the same state with one group of inputs set to ACCESS-OM2 / CICE's at the day:
SST+SSS, columns (heat, salt), currents, ice state, memory (the 60-day ring), all ocean (last2 + ring + ice).
Area means by band, K (psu) a day. Every row gets the same network noise."""
import os, sys, numpy as np, torch
os.environ.setdefault("MODE", "eval")
sys.path.insert(0, "/scratch/pawsey0364/txs156/OM2-emulator/research/joint")
import full as F, train as T, fast
from train import nat, npl, icep
DAYS, START = int(os.environ.get("DAYS", "3")), os.environ.get("START", "state_test_2550.pt")
device = torch.device("cuda", 0); torch.cuda.set_device(device); torch.manual_seed(0)
fast.FastJoint.noise = staticmethod(lambda B, H, W, dev: torch.randn(1, T.NOISE_CHANNELS, H, W, device=dev).expand(B, -1, -1, -1))
grid, normalisation, step, ice, joint, *_ = F.build(device)
s = torch.load(F.RUN / "best.pt", map_location=device, weights_only=False)
T.load_noisy(step.network.tendency_network, {k[len("tendency_network."):]: v for k, v in s["network"].items()})
T.load_noisy(ice.unet, s["ice"])
joint.core = joint._core
c = step.coupler
st = torch.load(F.RUN / START, map_location=device, weights_only=False)
label = "test" if "test" in START else "control"
d0 = F.day_of("2005-02-01") if label == "test" else F.day_of("1990-05-01")
first = st["day"]
day0 = d0 + first if label == "test" else d0 + first % 365
memory, ice_prev, ice_cur, parts, frazil = (st[k] for k in ("memory", "ice_prev", "ice_cur", "parts", "frazil"))
yr = int(str(np.datetime64(f"{nat.FIRST_YEAR}-01-01") + np.timedelta64(int(day0), "D"))[:4])
data = F.Data([yr - 1, yr, yr + 1], grid, normalisation, device)
loader = T.JointLoader(data, npl.GridTables(grid, device), device)
lat = torch.as_tensor(np.broadcast_to(grid.latitude[:, None], grid.mask.shape).ravel()[grid.ocean_cells].copy(), device=device)
area = c.cell_area.double()
bands = [("N 15-66", (lat > 15) & (lat <= 66)), ("tropics", lat.abs() <= 15), ("S 15-60", (lat < -15) & (lat >= -60)),
         ("Arctic", lat > 66), ("Antarctic", lat < -60)]
VARIANTS = ["drifted", "SST+SSS true", "columns true", "currents true", "ice true", "memory true", "all true"]
B = len(VARIANTS)
sums = {}
loader.request(torch.tensor([day0]))
with torch.no_grad():
    for day in range(DAYS):
        di = loader.get()
        if day + 1 < DAYS:
            loader.request(torch.tensor([day0 + day + 1]))
        tm = data.true_start(torch.tensor([day0 + day]), c.to_grid)
        l2, _, _ = data.ice_start(torch.tensor([day0 + day]), device)
        t_ip, t_ic = l2[:, :18], l2[:, 18:]
        for k in range(nat.STEPS_PER_DAY):
            inputs = {key: x.repeat(B, *[1] * (x.dim() - 1)) for key, x in npl.step_inputs(di, k).items()}
            last2 = memory.last2.repeat(B, 1, 1, 1).clone()
            ring = memory.ring.repeat(B, *[1] * (memory.ring.dim() - 1)).clone()
            ip, ic = ice_prev.repeat(B, 1, 1).clone(), ice_cur.repeat(B, 1, 1).clone()
            tl2 = tm.last2.to(last2.dtype)
            last2[1, [2, 3, 8, 9]] = tl2[0, [2, 3, 8, 9]]
            last2[2, [0, 1, 6, 7]] = tl2[0, [0, 1, 6, 7]]
            last2[3, [4, 5, 10, 11]] = tl2[0, [4, 5, 10, 11]]
            ip[4], ic[4] = t_ip[0].to(ip.dtype), t_ic[0].to(ic.dtype)
            ring[5] = tm.ring[0].to(ring.dtype)
            last2[6], ring[6], ip[6], ic[6] = tl2[0], tm.ring[0].to(ring.dtype), t_ip[0].to(ip.dtype), t_ic[0].to(ic.dtype)
            blocks = ring.unflatten(1, (2, nat.MEMORY_BLOCK_DAYS)).mean(2)
            joint.diag, joint.shared = {}, B
            with torch.autocast("cuda", dtype=torch.float16):
                pred, ice_new, parts_new, _, frazil_new = joint(last2, blocks, ip, ic, parts.repeat(B, 1, 1),
                                                               frazil.repeat(B, *[1] * (frazil.dim() - 1)), inputs)
            sums["network"] = sums.get("network", 0) + joint.diag["network"]
            # the drifted run carries on from row 0
            memory = nat.NativeMemory(memory.last2, memory.ring, memory.day_sum, memory.phase).advance(
                pred[:1].float(), inputs["steps"][:1], c)
            ice_prev, ice_cur, parts, frazil = ice_cur, ice_new[:1], parts_new[:1], frazil_new[:1]
n_steps = DAYS * nat.STEPS_PER_DAY
print(f"start {START} (day {first}), {DAYS} days; the network's tendency, K/day (SST) and psu/day (SSS), area means")
for v, name in ((0, "SST"), (1, "SSS")):
    print(f"  {name}: " + "".join(f"{b:>12s}" for b, _ in bands))
    for r, lab in enumerate(VARIANTS):
        x = sums["network"][r, v] / n_steps * nat.STEPS_PER_DAY
        print(f"  {lab:15s}" + "".join(f"{float((x[m] * area[m]).sum() / area[m].sum()):+12.4f}" for _, m in bands))
