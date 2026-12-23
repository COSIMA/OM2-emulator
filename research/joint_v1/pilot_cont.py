"""The pilot (joint_v1: old coupler, no CRPS, trained without the fold zipper) run free past day 400, to see whether
it also blows up at the fold. src now has the zipper; its parity set to +1 everywhere restores the pilot's network."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import full as F
_build = F.build
def build(device):
    out = _build(device)
    for net in (out[2], out[3]):
        for mod in net.modules():
            for b in ("parity1", "parity2", "parity_latent"):
                if hasattr(mod, b):
                    getattr(mod, b).fill_(1.0)
    return out
F.build = build
F.eval_main()
