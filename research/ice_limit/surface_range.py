"""native/surface_range.pt from surface_stats.pt: per cell and calendar month m, SST and SSS bounds = ACCESS-OM2's
min and max (1970-1980, at 1.5 h) over months m-1, m, m+1, widened by max(FLOOR, SHARE x that range): room for
the decades after 1980 (warming) and for a month's edges."""
import numpy as np, torch
FLOOR, SHARE = np.array([1.0, 0.5]), 0.25            # degC, psu
s = torch.load("/scratch/pawsey0364/txs156/OM2-emulator/research/ice_limit/surface_stats.pt", weights_only=False)
mn, mx = s["min"], s["max"]                          # (12, 2, N)
lo3 = np.minimum(np.minimum(np.roll(mn, 1, 0), mn), np.roll(mn, -1, 0))
hi3 = np.maximum(np.maximum(np.roll(mx, 1, 0), mx), np.roll(mx, -1, 0))
margin = np.maximum(FLOOR[None, :, None], SHARE * (hi3 - lo3))
lo, hi = lo3 - margin, hi3 + margin
assert np.isfinite(lo).all() and np.isfinite(hi).all()
torch.save({"lo": torch.from_numpy(lo).float(), "hi": torch.from_numpy(hi).float(), "floor": FLOOR.tolist(), "share": SHARE,
            "years": s["years"]}, "/scratch/pawsey0364/txs156/OM2-emulator/native/surface_range.pt")
w = hi - lo
print("bound width, SST degC: median %.1f p5 %.1f p95 %.1f; SSS psu: median %.1f p5 %.1f p95 %.1f" % (
    np.median(w[:, 0]), np.percentile(w[:, 0], 5), np.percentile(w[:, 0], 95), np.median(w[:, 1]), np.percentile(w[:, 1], 5), np.percentile(w[:, 1], 95)))
