import torch
R="/scratch/pawsey0364/txs156/OM2-emulator/native/joint_v6_wavelet_windows_016/"
def show(k,v,d=0):
    if hasattr(v,"shape"): print(" "*d,k,tuple(v.shape),v.dtype)
    elif isinstance(v,dict): print(" "*d,k,"dict",len(v)); [show(a,b,d+2) for a,b in list(v.items())[:12]]
    elif isinstance(v,(list,tuple)): print(" "*d,k,type(v).__name__,len(v)); [show(i,b,d+2) for i,b in enumerate(v[:8])]
    else: print(" "*d,k,v)
for f in ("diag_win10777.pt","state_win10777_30.pt"): show(f,torch.load(R+f,map_location="cpu",weights_only=False))
