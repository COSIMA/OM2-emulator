import torch, time
for y in (1972, 1977):
    t=time.time(); j=torch.load(f"ice/joint_{y}.pt", weights_only=False, mmap=True); print(y, "load", round(time.time()-t,2))
    for name in ("ice_last2","frazil_last","ice_parts_last","rest_noice","ice_daily"):
        x=j[name]; st=x.untyped_storage()
        print(f"  {name} shape {tuple(x.shape)} dtype {x.dtype} stride {x.stride()} storage {st.nbytes()/1e9:.2f} GB contiguous {x.is_contiguous()}")
    for name in ("ice_last2","frazil_last","ice_parts_last"):
        t=time.time(); z=torch.stack([j[name][k] for k in (50,200,300,120)]); print(f"  stack {name}: {time.time()-t:.2f} s", flush=True)
