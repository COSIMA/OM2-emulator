"""Is it seasonality? (1) When and where ACCESS-OM2's own |z| is extreme. (2) The failing 1972-02-01 rollout: which cell
and variable run away, and what their z was before the network touched them."""
import json, os
import numpy as np
os.environ["SEED"] = "42"
cells = ["".join(c["source"]) for c in json.load(open("/software/projects/pawsey0364/txs156/OM2-emulator/notebooks/Ocean_Emulator_Daily.ipynb"))["cells"]]
g = {"__name__": "diag"}
for i in (2, 4, 6, 7, 9, 10, 11, 13, 14, 15, 16, 17):
    exec(cells[i], g)
torch = g["torch"]; f = g["fields"]; P = 6; names = g["PROGNOSTIC"]; dates = g["dates"]
lat = np.asarray(f["latitude"]); lon = np.asarray(f["longitude"]); H, W = f["mask"].shape
la = (lat if lat.ndim == 2 else np.broadcast_to(lat[:, None], (H, W))).ravel()[f["ocean_index"].numpy()]
lo = (lon if lon.ndim == 2 else np.broadcast_to(lon[None, :], (H, W))).ravel()[f["ocean_index"].numpy()]
aice = f["aice"]
# (1) ACCESS-OM2's own extremes: by month of year and by ice cover.
days = torch.arange(0, len(dates), 3)
month = np.array([int(dates[d][5:7]) for d in days.tolist()])
print("(1) ACCESS-OM2's own |z| > 20, share by month of year (Jan..Dec) and share in cells with ice that day", flush=True)
for k in range(2, 6):
    z = f["state_z"][days, k].abs()
    big = (z > 20)
    n = big.sum(1).numpy()
    by_month = np.array([n[month == m].sum() for m in range(1, 13)]); tot = max(by_month.sum(), 1)
    icy = (big & (aice[days] > 0.15)).sum().item()
    print(f"  {names[k]:7s} count {int(tot):7d} | by month % {np.round(100 * by_month / tot).astype(int).tolist()} | in ice-covered cells {100 * icy / tot:.0f}%", flush=True)
# (2) The failing rollout.
step, coupler = g["step"], g["coupler"]
ck = torch.load("epoch2.ckpt", map_location="cpu", weights_only=False)["state_dict"]
step.load_state_dict({k[5:]: v for k, v in ck.items() if k.startswith("step.")}, strict=False)
first = g["day_index"]["1972-02-01"]
state = g["true_prior"]([first]); day = torch.tensor([first - 1], device=g["DEVICE"])
z0 = step.at_ocean(state[:, P:])[0]
print("(2) day 0 (ACCESS-OM2's own state, 1972-01-31): largest |z| per variable and where", flush=True)
for k in range(P):
    c = int(z0[k].abs().argmax()); print(f"  {names[k]:28s} {z0[k, c]:+8.1f} at lat {la[c]:6.1f} lon {lo[c]:6.1f}, ice {float(aice[first - 1, c]):.2f}", flush=True)
with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
    _, fp = coupler(state[:, :P], day)
    for k in range(5):
        day = day + 1
        forcing, fl = coupler(state[:, -P:], day)
        pred = step(state, forcing, coupler.mask, day, fp[:, :2], fl[:, :2])
        z = step.at_ocean(pred)[0].float(); fz = step.at_ocean(forcing)[0].float()
        print(f" day {k + 1} ({dates[int(day)]}):", flush=True)
        for v in range(P):
            zz = torch.nan_to_num(z[v], nan=1e9); c = int(zz.abs().argmax())
            print(f"   {names[v]:28s} max|z| {float(z[v].abs().max()):10.1f} at lat {la[c]:6.1f} lon {lo[c]:6.1f} ice {float(aice[int(day), c]):.2f} (input z there {float(step.at_ocean(state[:, -P:])[0, v, c]):+.1f})", flush=True)
        for v, name in enumerate(["heat", "freshwater", "tau_x", "tau_y"]):
            ff = torch.nan_to_num(fz[v], nan=1e9); c = int(ff.abs().argmax())
            print(f"   forcing {name:10s} max|z| {float(fz[v].abs().max()):10.1f} at lat {la[c]:6.1f} lon {lo[c]:6.1f}", flush=True)
        if not torch.isfinite(z).all(): break
        state = torch.cat([state[:, P:], pred], 1); fp = fl
