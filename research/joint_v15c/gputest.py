"""a GPU's memory and arithmetic: patterns written over most of its memory and read back; the same products and convolutions again and again, bit for bit"""
import torch, time, socket
d = torch.device("cuda"); t0 = time.time(); free = torch.cuda.mem_get_info()[0]; n = int(free * .6) // 4 // 16; bad = 0; B = []
for q in range(16): B.append((torch.arange(n, device=d, dtype=torch.int32) * 1103515245 + q * 12345))
for r in range(12):
    for q, b in enumerate(B):
        e = int((b != (torch.arange(n, device=d, dtype=torch.int32) * 1103515245 + q * 12345)).sum()); bad += e
        if e: print(f"GPUTEST memory round {r} block {q}: {e} wrong", flush=True)
print(f"GPUTEST {socket.gethostname()} memory {16 * n * 4 / 1e9:.0f} GB x 12 reads: {bad} wrong; {time.time() - t0:.0f} s", flush=True); del B; torch.cuda.empty_cache()
torch.manual_seed(0); a = torch.randn(6000, 6000, device=d, dtype=torch.float64); x = torch.randn(4, 64, 300, 360, device=d); w = torch.randn(64, 64, 3, 3, device=d); f = lambda: (a @ a, torch.nn.functional.conv2d(x, w), torch.exp(-a.abs()).cumsum(0)); ref = f(); dif = [0, 0, 0]
for r in range(150):
    for i, (p, q) in enumerate(zip(f(), ref)): dif[i] += int((p != q).sum())
print(f"GPUTEST arithmetic, 150 repeats: values that differ, product {dif[0]}, convolution {dif[1]}, exp+sum {dif[2]}; largest {float(max(z.abs().max() for z in ref)):.3g}; {time.time() - t0:.0f} s", flush=True)
