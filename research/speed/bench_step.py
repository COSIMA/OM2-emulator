"""Where does a daily training step's time go? One GCD, the current src (daily_fields_v5 / daily_coupler_v4)."""
import json, os, time
os.environ["SEED"] = "42"
cells = ["".join(c["source"]) for c in json.load(open("/software/projects/pawsey0364/txs156/OM2-emulator/notebooks/Ocean_Emulator_Daily.ipynb"))["cells"]]
g = {"__name__": "bench"}
for i in (2, 4, 6, 7, 9, 10, 11, 13, 14, 15, 16, 17):
    t = time.time(); exec(cells[i], g); print(f"cell {i}: {time.time()-t:.0f} s", flush=True)
torch = g["torch"]; step, coupler, DEVICE = g["step"], g["coupler"], g["DEVICE"]
network_prior, advance_history, true_prior = g["network_prior"], g["advance_history"], g["true_prior"]
P = 6
# Make the network non-trivial (persistence start has a zero last layer)
with torch.no_grad():
    for p in step.parameters(): p.add_(1e-3 * torch.randn_like(p))
opt = torch.optim.Adam(step.parameters(), lr=1e-5)
day0 = g["day_index"]["1990-03-01"]

def sync(): torch.cuda.synchronize()
def timeit(fn, n=5, warm=2):
    for _ in range(warm): fn()
    sync(); t = time.time()
    for _ in range(n): fn()
    sync(); return (time.time() - t) / n

for B in (4, 8, 16, 32):
    first = torch.arange(B) * 37 + day0
    prior, history = true_prior(first)
    day = first.to(DEVICE)
    torch.cuda.reset_peak_memory_stats()
    def coupler_only():
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            coupler(prior[:, -P:], day)
    def records_only():
        g["_day_records"](coupler.weather, coupler.day_month[day], 8 * coupler.day_of_month[day]).to(DEVICE)
    with torch.no_grad():
        forcing, fl = coupler(prior[:, -P:], day)
        _, fp = coupler(prior[:, :P], day - 1)
    seen = network_prior(prior, history, coupler.to_grid)
    def net_fwd_nograd():
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            step(seen, forcing, coupler.mask, day, fp[:, :2], fl[:, :2])
    def one_day_free():
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            f, flx = coupler(prior[:, -P:], day)
            step(network_prior(prior, history, coupler.to_grid), f, coupler.mask, day, fp[:, :2], flx[:, :2])
    def window(k):
        def run():
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                state, hist, fprev, d = prior, history, fp, day.clone()
                loss = 0
                for _ in range(k):
                    f, flx = coupler(state[:, -P:], d)
                    pred = step(network_prior(state, hist, coupler.to_grid), f, coupler.mask, d, fprev[:, :2], flx[:, :2])
                    loss = loss + pred.float().square().mean()
                    hist = advance_history(hist, state, step.at_ocean, P)
                    state = torch.cat([state[:, P:], pred.to(state.dtype)], 1); fprev = flx; d = d + 1
            loss.backward(); opt.step()
            torch.clear_autocast_cache()
        return run
    r = {"records gather+copy": timeit(records_only), "coupler fwd": timeit(coupler_only),
         "step fwd (no grad)": timeit(net_fwd_nograd), "free day": timeit(one_day_free),
         "1-day fwd+bwd": timeit(window(1), n=3), "4-day fwd+bwd": timeit(window(4), n=3)}
    print(f"B={B:3d} " + " | ".join(f"{k} {v*1000:7.1f} ms" for k, v in r.items())
          + f" | per sample-day 4d: {r['4-day fwd+bwd']/4/B*1000:.1f} ms, free: {r['free day']/B*1000:.1f} ms"
          + f" | peak {torch.cuda.max_memory_allocated()/2**30:.1f} GiB", flush=True)
