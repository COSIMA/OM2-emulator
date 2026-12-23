"""Find where the daily training rollout's gradient turns NaN."""
import json, sys, time
import numpy as np, torch
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment.daily import DailyCoupler, FluxFormStep, STATE, daily_training_rollout
dev = torch.device("cuda:0")
C = "/scratch/pawsey0364/txs156/OM2-emulator/cache/"
fields = torch.load(C + "daily_fields_v2.pt", weights_only=False, mmap=True)
inputs = torch.load(C + "daily_coupler_v2.pt", weights_only=False, mmap=True)
weather = torch.load("/tmp/om2-emulator/coupler_weather_all_v1.pt", weights_only=False, mmap=True)["atmosphere"]
coupler = DailyCoupler(fields, inputs, weather, [STATE.index(v) for v in ("sst", "u_surf", "v_surf", "sss")], dev)
nb = json.load(open("/software/projects/pawsey0364/txs156/OM2-emulator/notebooks/Ocean_Emulator_UNet.ipynb"))["cells"]
g = {"__name__": "nan", "torch": torch, "nn": torch.nn, "F": torch.nn.functional, "np": np, "checkpoint": torch.utils.checkpoint.checkpoint}
exec("".join(nb[16]["source"]), g); exec("".join(nb[17]["source"]), g)
torch.manual_seed(0)
unet = g["UNet"](input_channel_count=16, output_channel_count=6, width_multiplier=4, width_channel_count=16)
step = FluxFormStep(g["ForwardEmulator"](unet, n_prognostic=6), fields).to(dev)
dates = fields["dates"]
day = int(dates.index("2010-06-15"))
prior = coupler.to_grid(fields["state_z"][[day - 2, day - 1]].to(dev).float().reshape(1, 2 * 6, -1)[:, :, :] .reshape(2, 6, -1)).reshape(1, 12, 300, 360)
d = torch.tensor([day], device=dev)
def gradcheck(name, loss):
    step.zero_grad(); loss.backward()
    bad = [n for n, p in step.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    print(f"{name}: loss {loss.item():.4g}, non-finite grads in {len(bad)} tensors {bad[:3]}", flush=True)
import Experiment.daily as daily_module
for label, free, recompute in (("free 0, 30 scored, recompute", 0, True), ("free 0, 30 scored, no recompute", 0, False),
                               ("free 5, 30 scored, recompute", 5, True)):
    start = dates.index("2010-06-01") - free
    prior = coupler.to_grid(fields["state_z"][[start - 2, start - 1]].to(dev).float()).reshape(1, 12, 300, 360)
    original = daily_module.recompute_in_backward
    if not recompute:
        daily_module.recompute_in_backward = lambda fn, *args, use_reentrant=False: fn(*args)
    step.zero_grad()
    preds, monthly, _ = daily_training_rollout(step, coupler, prior, start, free, 30)
    daily_module.recompute_in_backward = original
    big = preds.detach().abs().amax(dim=(0, 2, 3, 4))
    print(f"{label}: preds finite {torch.isfinite(preds).all().item()}, max|z| every 5th day {[round(x, 1) for x in big.tolist()[::5]]}, "
          f"monthly finite {torch.isfinite(monthly).all().item()}", flush=True)
    gradcheck(f"  {label}, surface loss", preds[:, :, 2:].pow(2).mean())
