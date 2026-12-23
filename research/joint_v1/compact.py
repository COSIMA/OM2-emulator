"""Rewrite joint_YYYY.pt with every array contiguous in day-major order and owning its storage. prep.py saved ice_last2
and ice_parts_last as views of the ingest's cell-major arrays: a day's slice was scattered over a 30 GB storage and one
read took ~40 s.   python compact.py YEAR"""
import sys, time
from pathlib import Path
import torch
ICE = Path("/scratch/pawsey0364/txs156/OM2-emulator/ice")
y = int(sys.argv[1]); t = time.time()
j = torch.load(ICE / f"joint_{y}.pt", weights_only=False)      
out = {k: (v.contiguous().clone() if torch.is_tensor(v) else v) for k, v in j.items()}
for k, v in out.items():
    if torch.is_tensor(v):
        assert v.is_contiguous() and v.untyped_storage().nbytes() == v.numel() * v.element_size(), k
        assert torch.equal(v[::37], j[k][::37]), k
torch.save(out, ICE / f"joint_{y}.pt.tmp")
del j
(ICE / f"joint_{y}.pt.tmp").rename(ICE / f"joint_{y}.pt")
print(y, f"compacted in {time.time() - t:.0f} s,", (ICE / f"joint_{y}.pt").stat().st_size / 1e9, "GB", flush=True)
