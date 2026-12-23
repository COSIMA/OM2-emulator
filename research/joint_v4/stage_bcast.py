"""Copy files from /scratch to every node's NVMe, reading each byte from /scratch once: a file's owner node reads it in
chunks and broadcasts them over the interconnect (RCCL, GPU to GPU) to the other nodes, which write them locally.
All 8 nodes reading a full copy each from /scratch ran at the filesystem's shared ~17 GB/s (1.15 TB a node in 543 s,
2026-12-13); this reads 1/N of it a node.

srun -N NODES --ntasks-per-node=STREAMS --gres=gpu:8 python stage_bcast.py LISTFILE
LISTFILE: lines "source destination". Stream s of every node handles the files i with i % STREAMS == s, owned by node
(i // STREAMS) % NODES; a file already complete on every node is skipped. Prints GB/s per node at the end.
"""
import os, sys, time, threading, queue
import torch, torch.distributed as dist

CHUNK = 256 << 20
rank, world = int(os.environ["SLURM_PROCID"]), int(os.environ["SLURM_NTASKS"])
local, nodes = int(os.environ["SLURM_LOCALID"]), int(os.environ["SLURM_NNODES"])
streams = world // nodes
node = rank // streams
torch.cuda.set_device(local)
dist.init_process_group("nccl", rank=rank, world_size=world, device_id=torch.device("cuda", local))
groups = [dist.new_group([n * streams + s for n in range(nodes)]) for s in range(streams)]
group = groups[local]

pairs = [l.split() for l in open(sys.argv[1]) if l.strip()]
mine = [(i, src, dst) for i, (src, dst) in enumerate(pairs) if i % streams == local]
dev = torch.device("cuda", local)

# a writer thread so the next broadcast overlaps this chunk's NVMe write; buffers recycled through a pool
pool = queue.Queue()
for _ in range(3):
    pool.put(torch.empty(CHUNK, dtype=torch.uint8, pin_memory=True))
writes = queue.Queue(maxsize=2)
def writer():
    while True:
        item = writes.get()
        if item is None:
            return
        if item[0] == "close":
            os.close(item[1]); continue
        fd, off, buf, n = item
        mv = memoryview(buf.numpy())[:n]
        done = 0
        while done < n:
            done += os.pwrite(fd, mv[done:], off + done)
        pool.put(buf)
thread = threading.Thread(target=writer); thread.start()

gpu = torch.empty(CHUNK, dtype=torch.uint8, device=dev)
start, moved = time.time(), 0
for i, src, dst in mine:
    owner = ((i // streams) % nodes) * streams + local
    size = os.stat(src).st_size
    have = torch.tensor([int(os.path.exists(dst) and os.stat(dst).st_size == size)], device=dev)
    dist.all_reduce(have, op=dist.ReduceOp.MIN, group=group)
    if have.item():
        continue
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    out = os.open(dst, os.O_WRONLY | os.O_CREAT, 0o644)
    os.ftruncate(out, size)
    inp = os.open(src, os.O_RDONLY) if rank == owner else None
    for off in range(0, size, CHUNK):
        n = min(CHUNK, size - off)
        buf = pool.get()
        if rank == owner:
            mv, done = memoryview(buf.numpy())[:n], 0
            while done < n:
                done += os.preadv(inp, [mv[done:]], off + done)
            gpu[:n].copy_(buf[:n], non_blocking=True)
        dist.broadcast(gpu[:n], owner, group=group)
        if rank != owner:
            buf[:n].copy_(gpu[:n])
        torch.cuda.synchronize()
        writes.put((out, off, buf, n))
        moved += n
    writes.put(("close", out))
    if inp is not None:
        os.close(inp)

writes.put(None); thread.join()
total = torch.tensor([moved], dtype=torch.float64, device=dev)
dist.all_reduce(total, group=dist.group.WORLD)
dt = time.time() - start
if rank == 0:
    print(f"staged {total.item() / nodes / 1e9:.0f} GB a node in {dt:.0f} s: "
          f"{total.item() / nodes / 1e9 / max(dt, 1e-9):.2f} GB/s a node", flush=True)
dist.destroy_process_group()
