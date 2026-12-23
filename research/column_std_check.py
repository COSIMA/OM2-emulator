"""Surface std floor: ACCESS-OM2's own max |z| (and 99.99th percentile) if the seasonal std is floored at f x the cell's annual rms."""
import torch, numpy as np
f = torch.load("/scratch/pawsey0364/txs156/OM2-emulator/cache/daily_fields_v3.pt", weights_only=False, mmap=True)
std = f["state_std"].float(); doy = f["day_of_year"]
days = torch.arange(0, len(doy), 5)
rms = std.pow(2).mean(0).sqrt()                                    # (6, N)
names = ["OHC", "FWC", "SST", "SSS", "u", "v"]
for k in range(2, 6):
    anomaly = f["state_z"][days, k].float() * std[doy[days], k]     # (D, N) physical anomaly
    row = []
    for frac in (0.1, 0.2, 0.3, 0.5, 1.0):
        s = torch.maximum(std[doy[days], k], frac * rms[k])
        z = (anomaly / s).abs()
        row.append(f"floor {frac:.1f}: max {z.max():6.1f} q99.99 {torch.quantile(z.flatten()[::97], 0.9999):5.1f}")
    print(names[k], " | ".join(row), flush=True)
    s = std[:, k]
    print(f"   cells with seasonal std min < 10% of annual rms: {int((s.min(0).values < 0.1 * rms[k]).sum())}, < 30%: {int((s.min(0).values < 0.3 * rms[k]).sum())}", flush=True)
