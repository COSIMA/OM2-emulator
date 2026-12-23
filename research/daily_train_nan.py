"""Replay epoch 3's 5-day training rollouts from the epoch-2 checkpoint, under 16-bit autocast as in training, and
report the first non-finite network output, flux or state."""
import json, os, sys
os.environ["SEED"] = "42"
cells = ["".join(c["source"]) for c in json.load(open("/software/projects/pawsey0364/txs156/OM2-emulator/notebooks/Ocean_Emulator_Daily.ipynb"))["cells"]]
g = {"__name__": "diag"}
for i in (2, 4, 6, 7, 9, 10, 11, 13, 14, 15, 16, 17):
    exec(cells[i], g)
torch = g["torch"]; step, coupler, P, DEVICE = g["step"], g["coupler"], 6, g["DEVICE"]
ckpt = torch.load("epoch2.ckpt", map_location="cpu", weights_only=False)["state_dict"]
own = {k[len("step."):]: v for k, v in ckpt.items() if k.startswith("step.")}
missing = step.load_state_dict(own, strict=False); print("loaded; missing", len(missing.missing_keys), "unexpected", len(missing.unexpected_keys), flush=True)
mfd, ml, months = g["month_first_day"], g["month_length"], g["months"]
train = list(range(g["month_index"]["1971-01"], g["month_index"]["2000-11"] + 1))
torch.manual_seed(0)
bad = 0; worst = []
for trial in range(6):
    for chunk in range(0, len(train), 32):
        sm = torch.tensor(train[chunk:chunk + 32])
        first = mfd[sm] + (torch.rand(len(sm)) * ml[sm]).long()
        state = g["true_prior"](first)
        day = first.to(DEVICE) - 1
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            _, fp = coupler(state[:, :P], day)
            for k in range(5):
                day = day + 1
                forcing, fl = coupler(state[:, -P:], day)
                tend = step.network.tendency_network(torch.cat([state, forcing], 1).contiguous(memory_format=torch.channels_last),
                                                     coupler.mask.to(state.dtype)[None, None])
                pred = step(state, forcing, coupler.mask, day, fp[:, :2], fl[:, :2])
                z = step.at_ocean(pred)
                rows_bad = (~torch.isfinite(z)).flatten(1).any(1) | (~torch.isfinite(fl)).flatten(1).any(1) | (~torch.isfinite(forcing)).flatten(1).any(1) | (~torch.isfinite(tend)).flatten(1).any(1)
                worst.append(float(z.abs().amax()))
                if rows_bad.any():
                    for r in rows_bad.nonzero().flatten().tolist()[:3]:
                        print(f"trial {trial} sample {months[int(sm[r])]} first day {g['dates'][int(first[r])]} day {k}: "
                              f"forcing finite {bool(torch.isfinite(forcing[r]).all())} max|f| {forcing[r].abs().max():.1f} | "
                              f"tendency finite {bool(torch.isfinite(tend[r]).all())} max|tend| {tend[r].float().abs().max():.1f} | "
                              f"state finite {bool(torch.isfinite(z[r]).all())} | max|state in| {state[r].abs().max():.1f}", flush=True)
                    bad += 1
                    break
                state = torch.cat([state[:, P:], pred], 1); fp = fl
    print(f"trial {trial}: bad batches so far {bad}; max |z| seen {max(worst):.1f}", flush=True)
    if bad >= 3: break
