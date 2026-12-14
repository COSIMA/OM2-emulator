import sys, torch
sys.path.insert(0, "/scratch/pawsey0364/txs156/OM2-emulator/research/ice")
import pilot
y = pilot.Year(1970, "cpu")
for k in ("state", "tend", "to_ocean", "ocean", "atm"):
    setattr(y, k, getattr(y, k).clone())          # into memory, read sequentially
st = pilot.stats(y)
torch.save(st, pilot.ICE / "stats_1970.pt")
for k, v in st.items():
    print(k, [f"{x:.3g}" for x in v.tolist()], flush=True)
