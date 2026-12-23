"""v14's starting barotropic states: baro.py over ACCESS-OM2's own wind stress (rerun's ocean_step_flux tau_x, tau_y at the corners, less
the fitted mean the model takes off), every year at once from rest on 1 November before -> ugrid/fast_<y>.pt {"fast": (days, 3, N) float32}"""
import os, sys, time, numpy as np, torch, netCDF4, concurrent.futures as cf
os.environ["MODE"] = "eval"
import full, baro; nat = full.nat
R = "/scratch/pawsey0364/txs156/OM2-emulator/rerun/"; YS = list(range(1970, 2019)); OUT = nat.NATIVE_CACHE / "ugrid"
def read(a):
    y, m, cells = a
    if y < 1970: return None
    with netCDF4.Dataset(R + f"{y}/ocean/ocean_step_flux__{y}_{m:02d}.nc") as g:
        x = np.stack([np.ma.filled(g[k][:], 0).astype(np.float32).reshape(g[k].shape[0], -1)[:, cells] for k in ("tau_x", "tau_y")], 1)
    p = f"/dev/shm/om2_tau_{y}_{m}.npy"; np.save(p, x); return p
def main():
    dev = torch.device("cuda", 0); grid, norm, step, *_ = full.build(dev); c = step.coupler; cells = np.asarray(grid.ocean_cells); H, W = grid.mask.shape; idx = torch.as_tensor(cells, device=dev)
    B = baro.Barotropic(dev); n = len(YS); s = tuple(torch.zeros(n, H, W, dtype=torch.float64, device=dev) for _ in range(3)); t0 = time.time()
    out = {y: [] for y in YS}; ms = [(-1, 11), (-1, 12)] + [(0, m) for m in range(1, 13)]; dep = 0.0; cnt = 0
    with cf.ProcessPoolExecutor(49, mp_context=__import__("multiprocessing").get_context("spawn")) as ex:
        ask = lambda k: [ex.submit(read, (y + ms[k][0], ms[k][1], cells)) for y in YS]; nxt = ask(0)
        for k, (dy, m) in enumerate(ms):
            fs = [f.result() for f in nxt]; nxt = ask(k + 1) if k + 1 < len(ms) else None
            xs = [None if p is None else np.load(p, mmap_mode="r") for p in fs]; L = [int((np.datetime64(f"{y + dy}-{m:02d}", "M") + 1).astype("datetime64[D]").astype(int) - np.datetime64(f"{y + dy}-{m:02d}", "M").astype("datetime64[D]").astype(int)) * 16 for y in YS]
            first = [int((np.datetime64(f"{y + dy}-{m:02d}-01") - np.datetime64(f"{nat.FIRST_YEAR}-01-01")).astype(int)) * 16 for y in YS]
            for q in range(max(L)):
                if q % 16 == 0 and dy == 0:
                    z = torch.stack(s, 1).flatten(2)[:, :, idx].float().cpu()
                    for i, y in enumerate(YS):
                        if q < L[i]: out[y].append(z[i].clone())
                on = torch.tensor([q < l and x is not None for l, x in zip(L, xs)], device=dev)
                tau = torch.from_numpy(np.stack([np.asarray(x[min(q, l - 1)]) if x is not None else np.zeros((2, len(cells)), np.float32) for x, l in zip(xs, L)])).to(dev).double()
                assert float(tau.abs().max()) < 30, f"bad stress on the GPU: {float(tau.abs().max())} at {divmod(int(tau.abs().argmax()), tau.shape[1] * tau.shape[2])}, month {dy} {m} step {q}; in the file's copy {max(float(np.abs(np.asarray(x[min(q, l - 1)])).max()) for x, l in zip(xs, L) if x is not None)}"
                mean = norm._flux(torch.tensor([max(f, 0) + min(q, l - 1) for f, l in zip(first, L)], device=dev))[:, 2:4].double()
                d = (tau - mean) * on[:, None, None]; g = torch.zeros(n, 2, H * W, dtype=torch.float64, device=dev); g[:, :, idx] = d; g = g.view(n, 2, H, W)
                if dy == 0 and q % 40 == 0: dep = dep + torch.stack([d.mean(0).flatten(), tau.mean(0).flatten(), (d ** 2).mean(0).flatten()]); cnt += 1
                new = B(*s, g[:, 0], g[:, 1], torch.zeros_like(s[0])); s = tuple(torch.where(on[:, None, None], a, b) for a, b in zip(new, s))
                assert float(s[0].abs().max()) < 10, f"sea level {float(s[0].abs().max())} m at year, cell {divmod(int(s[0].abs().argmax()), H * W)}, month {dy} {m} step {q}; stress {float(tau.abs().max())}, mean {float(mean.abs().max())}, water before"
            for p in fs:
                if p: os.unlink(p)
            x = s[0]; o = B.tm[None]; ck = ((x - 0.25 * (torch.roll(x, 1, 1) + torch.roll(x, -1, 1) + torch.roll(x, 1, 2) + torch.roll(x, -1, 2))) * o * torch.roll(o, 1, 1) * torch.roll(o, -1, 1) * torch.roll(o, 1, 2) * torch.roll(o, -1, 2))[:, 1:-1]; print(f"HIND cell-to-cell noise {float(ck.pow(2).mean().sqrt()) * 100:.3f} cm")
            b = s[0].flatten(1)[:, idx]; print(f"HIND month {dy} {m}: {time.time() - t0:.0f} s; |b| rms {float(b.pow(2).mean().sqrt()) * 100:.2f} cm, largest {float(b.abs().max()):.2f} m; volume {float((b * c.cell_area.double()).sum(1).abs().max() / c.cell_area.double().sum()):.1e} m; finite {bool(torch.isfinite(b).all())}", flush=True)
    dep = dep / cnt; print(f"HIND the fitted mean: rms of the mean departure {float(dep[0].pow(2).mean().sqrt()):.4f} N/m2, of the mean stress {float(dep[1].pow(2).mean().sqrt()):.4f}, of the departure {float(dep[2].mean().sqrt()):.4f}")
    for y in YS:
        x = torch.stack(out[y]); assert torch.isfinite(x).all() and len(x) in (365, 366); torch.save({"fast": x}, OUT / f"fast_{y}.pt.tmp"); os.replace(OUT / f"fast_{y}.pt.tmp", OUT / f"fast_{y}.pt")
    print("HIND done", flush=True)
if __name__ == "__main__": main()
