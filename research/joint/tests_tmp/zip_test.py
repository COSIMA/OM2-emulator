import sys, torch
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
sys.path.insert(0, "/scratch/pawsey0364/txs156/OM2-emulator/research/ice")
from Experiment import native as nat
from Emulator.om2_model_utils import UNet, fold_parity
import pilot as icep
s = torch.load("/scratch/pawsey0364/txs156/OM2-emulator/native/joint_pilot/checkpoint.pt", map_location="cpu", weights_only=False)
net = nat.native_network(4) if False else None
# ocean: find width from the checkpoint
w1 = s["network"]["tendency_network.enc1.conv.weight"].shape[0]
cin = s["network"]["tendency_network.enc1.conv.weight"].shape[1]
print("ocean enc1", w1, cin)
ice_w1 = s["ice"]["enc1.conv.weight"].shape[0]; print("ice enc1", ice_w1)
u = UNet(input_channel_count=icep.N_IN, output_channel_count=icep.OUTPUTS, width_multiplier=icep.WIDTH, width_channel_count=16, vector_inputs=icep.VECTOR_INPUTS)
print("ice load:", u.load_state_dict(s["ice"], strict=True))
x = torch.randn(1, icep.N_IN, 300, 360); m = torch.ones(1, 1, 300, 360)
with torch.no_grad():
    y = u(x, m)
print("ice out", tuple(y.shape), bool(torch.isfinite(y).all()))
print("parity check", fold_parity(5).tolist())
