"""Reset the drift weights in native/drift_pilot/checkpoint.pt to 1: the epoch-17 check's weights were mostly the
blow-up's artefact (months with every member astray counted as departure 0; fixed in native_freerun.DriftWatch)."""
import shutil, torch
ck = "/scratch/pawsey0364/txs156/OM2-emulator/native/drift_pilot/checkpoint.pt"
shutil.copy(ck, ck.replace(".pt", "_epoch17_artefact_weights.pt"))
s = torch.load(ck, map_location="cpu", weights_only=False)
print("epoch", s["epoch"], "level", s["level"], "weighted before", int((s["drift_weight"] > 1).sum()))
s["drift_weight"] = torch.ones_like(s["drift_weight"])
torch.save(s, ck + ".tmp"); import os; os.replace(ck + ".tmp", ck)
print("weighted after", int((s["drift_weight"] > 1).sum()))
