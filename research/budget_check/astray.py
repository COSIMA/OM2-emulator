import sys, torch, numpy as np
from pathlib import Path
d = Path(sys.argv[1])
days, rows = [], []
for f in sorted(d.glob("member_*.pt")):
    m = torch.load(f, weights_only=False)
    a = m["astray_day"] - m["first_day"] if m["astray_day"] >= 0 else -1
    days.append(a)
    x = m["daily"].numpy()
    rows.append(x)
days = np.array(days)
print("astray day (from start) per member:", sorted(days.tolist()))
print("never astray:", int((days < 0).sum()), "of", len(days))
x = np.stack(rows)
names = m["globals"]
for t in [0, 5, 10, 20, 30, 45, 60, 90, 120, 180, 270, 364]:
    if t < x.shape[1]:
        print(f"day {t:3d}", " ".join(f"{n[:8]}={np.nanmedian(x[:, t, i]):.4g}" for i, n in enumerate(names) if i in (2, 3, 4, 6)))
