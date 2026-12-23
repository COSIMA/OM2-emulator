"""Where does the 1-year daily control go NaN? Runs the test notebook's cells, then the control day by day."""
import json, os
os.environ["SEED"] = "42"
cells = ["".join(c["source"]) for c in json.load(open("daily_test.ipynb"))["cells"]]
g = {"__name__": "diag"}
for i in (2, 4, 6, 7, 9, 10, 11, 13, 14, 15, 16, 17, 19, 20):
    exec(cells[i], g)
torch = g["torch"]; step, coupler, P = g["step"], g["coupler"], 6
pass
first = g["day_index"][g["CONTROL_YEAR"][0]]
dates = g["dates"]
for label, dissip in (("persistence start", g["dissipation"]),):
    if dissip is None:
        with torch.no_grad():
            for p in step.network.tendency_network.dec3.parameters(): p.zero_()
        dissip = g["dissipation"]
    state = g["true_prior"]([first]); day = torch.tensor([first - 1], device=g["DEVICE"])
    with torch.no_grad():
        _, fp = coupler(state[:, :P], day)
        for k in range(365):
            day = day + 1
            forcing, fl = coupler(state[:, -P:], day)
            pred = step(state, forcing, coupler.mask, day, fp[:, :2], fl[:, :2])
            pred = torch.where(torch.tensor([False, False, True, True, True, True], device=pred.device)[:, None, None], dissip(pred), pred)
            z = step.at_ocean(pred)[0]
            big = z.abs().amax(-1)
            phys = step.physical(z[None], day)[0]
            if k % 30 == 0 or not torch.isfinite(z).all() or not torch.isfinite(fl).all():
                print(label, dates[int(day)], "max|z|", [round(x, 1) for x in big.tolist()],
                      "| SST K min/max", round(phys[2].min().item(), 1), round(phys[2].max().item(), 1),
                      "| SSS min", round(phys[3].min().item(), 2), "| flux finite", bool(torch.isfinite(fl).all()),
                      "| forcing max|z|", round(forcing.abs().max().item(), 1), flush=True)
            if not torch.isfinite(z).all() or not torch.isfinite(fl).all():
                bad = (~torch.isfinite(z)).any(0).nonzero()[:5].squeeze(1)
                print("  first NaN cells", bad.tolist(), "channels", (~torch.isfinite(z)).any(1).tolist(), flush=True)
                break
            state = torch.cat([state[:, P:], pred], 1); fp = fl
