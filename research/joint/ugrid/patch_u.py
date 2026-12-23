"""The corner-velocity (U-grid) training files, next to the tracer-cell ones (2026-12-16):
    native/ugrid/trainu_YYYY.pt  train_YYYY.pt's daily, day_last2 (u, v channels from vel_YYYY.pt), aice, first_step
    ice/ugrid/joint3u_YYYY.pt    joint3_YYYY.pt's ice_daily, ice_last2 (ice u, v channels from icevel_YYYY.pt)
full.Data reads these over the originals when UGRID=1.   python patch_u.py YEAR"""
import sys, time, torch
R = "/scratch/pawsey0364/txs156/OM2-emulator"
y = int(sys.argv[1]); t0 = time.time(); S = 16
L = lambda p: torch.load(p, weights_only=False, mmap=True)
vel, ivel = L(f"{R}/native/ugrid/vel_{y}.pt"), L(f"{R}/ice/ugrid/icevel_{y}.pt")["state"]
t = L(f"{R}/native/train_{y}.pt")
daily, last2 = t["daily"].clone(), t["day_last2"].clone()
assert daily.shape[0] == vel["daily"].shape[0], (daily.shape, vel["daily"].shape)
daily[:, 4:6] = vel["daily"]
last2[:, [4, 5, 10, 11]] = vel["day_last2"]
torch.save({"daily": daily, "day_last2": last2, "aice": t["aice"].clone(), "first_step": t["first_step"]},
           f"{R}/native/ugrid/trainu_{y}.pt.tmp")
j = L(f"{R}/ice/joint3_{y}.pt")
D = j["ice_daily"].shape[0]
assert ivel.shape[0] >= D * S, (ivel.shape, D)
iv = ivel[:D * S].view(D, S, 2, -1)
idaily, ilast2 = j["ice_daily"].clone(), j["ice_last2"].clone()
idaily[:, 16:18] = iv.double().mean(1).float()
ilast2[:, 16:18] = iv[:, -2]; ilast2[:, 34:36] = iv[:, -1]
torch.save({"ice_daily": idaily, "ice_last2": ilast2}, f"{R}/ice/ugrid/joint3u_{y}.pt.tmp")
import os
os.rename(f"{R}/native/ugrid/trainu_{y}.pt.tmp", f"{R}/native/ugrid/trainu_{y}.pt")
os.rename(f"{R}/ice/ugrid/joint3u_{y}.pt.tmp", f"{R}/ice/ugrid/joint3u_{y}.pt")
print(f"{y}: done, {time.time() - t0:.0f} s", flush=True)
