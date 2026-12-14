import mmap, os, torch, resource, time
def mem():
    f = open(f"/proc/{os.getpid()}/status").read()
    g = {l.split(':')[0]: l.split(':')[1].strip() for l in f.splitlines()}
    return g["RssAnon"], g["RssFile"], g.get("RssShmem")
for opt in ("private", "shared"):
    if opt == "shared":
        torch.serialization.set_default_mmap_options(mmap.MAP_SHARED)
    d = torch.load("/scratch/pawsey0364/txs156/OM2-emulator/ice/ice_year_1971.pt", weights_only=False, mmap=True)
    x = d["state"][1000:1500].float().sum()
    print(opt, "after load+touch 500 steps:", mem(), flush=True)
    del d, x
