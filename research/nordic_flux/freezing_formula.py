"""Which freezing point holds ACCESS-OM2's SST? From the rerun's 1981 states (every 40th step): the SST of the coldest
cells against SSS, and the linear fit T = a + b S of the SST at cells under thick ice (aice > 0.9), against MOM5's
options: linear -0.054 S (CICE's ktherm=1) and the UNESCO/Millero formula."""
import sys, torch, numpy as np
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
yf = torch.load(nat.NATIVE_CACHE / "year_1981.pt", weights_only=False, mmap=True)
tr = torch.load(nat.NATIVE_CACHE / "train_1981.pt", weights_only=False, mmap=True)
idx = list(range(0, yf["state"].shape[0], 40))
sst = torch.stack([yf["state"][i, 2] for i in idx]).numpy(); sss = torch.stack([yf["state"][i, 3] for i in idx]).numpy()
aice = torch.stack([tr["aice"][i] for i in idx]).float().numpy()
millero = lambda S: -0.0575 * S + 1.710523e-3 * S ** 1.5 - 2.154996e-4 * S ** 2
for name, f in (("linear -0.054 S", lambda S: -0.054 * S), ("Millero (UNESCO)", millero)):
    d = sst - f(sss)
    print(f"{name:18s}: SST - Tf over all cells and steps: min {d.min():+.4f}, 0.01% {np.percentile(d, 0.01):+.4f}, 0.1% {np.percentile(d, 0.1):+.4f};"
          f" under ice (aice > 0.9) median {np.median(d[aice > 0.9]):+.4f}, 1-99% {np.percentile(d[aice > 0.9], 1):+.4f} {np.percentile(d[aice > 0.9], 99):+.4f}")
ice = aice > 0.9
b, a = np.polyfit(sss[ice], sst[ice], 1)
print(f"fit under ice: SST = {a:+.4f} {b:+.4f} S  (n {ice.sum()}, SSS {sss[ice].min():.1f}-{sss[ice].max():.1f})")
