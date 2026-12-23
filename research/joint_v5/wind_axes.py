"""is the ice network's wind on true east/north or on the grid's axes? Against ACCESS-OM2's free-drift direction: correlation of ice velocity
(grid axes) with the wind as given, and with the wind rotated by the grid's angle; by rows. Then the fold's parity of both."""
import numpy as np, torch
torch.Tensor.pin_memory = lambda self, *a, **k: self
import full; from full import T, nat, npl, icep, fast; from pathlib import Path
import netCDF4
npl.WEATHER_PATH = Path("/scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt"); dev = torch.device("cpu")
grid, norm, step, ice, joint, losses, mask, area = full.build(dev); cells = grid.ocean_cells; J = cells // 360; I = cells % 360
with netCDF4.Dataset(T.ROOT / "rerun_step/output000/ocean/ocean_grid.nc") as g:
    print([v for v in g.variables]); la = np.ma.filled(g["geolat_t"][:], np.nan); lo = np.ma.filled(g["geolon_t"][:], np.nan)
# the angle of the grid's i direction from east, from neighbouring centres (land filled: nan)
def xyz(a, o): a, o = np.deg2rad(a), np.deg2rad(o); return np.stack([np.cos(a) * np.cos(o), np.cos(a) * np.sin(o), np.sin(a)])
P = xyz(la, lo); di = np.roll(P, -1, 2) - np.roll(P, 1, 2); a, o = np.deg2rad(la), np.deg2rad(lo)
E_ = np.stack([-np.sin(o), np.cos(o), 0 * o]); N_ = np.stack([-np.sin(a) * np.cos(o), -np.sin(a) * np.sin(o), np.cos(a)])
th = np.arctan2((di * N_).sum(0), (di * E_).sum(0)).ravel()[cells]
data = full.Data(range(2004, 2005), grid, norm, dev)
A, V, O = [], [], []
for t in range(0, 350, 7):
    d = torch.tensor([full.day_of("2004-01-01") + t]); w = data.atm9[2004][t * 16 // 2 if data.atm9[2004].shape[0] < 5000 else t * 16].float().numpy()
    l2, _, _ = data.ice_start(d, dev) if t else (None, None, None)
    if l2 is None: continue
    x = ice.state_norm.denorm(l2[:, 18:])[0].numpy() if hasattr(getattr(ice, "state_norm", None), "denorm") else l2[0, 18:].numpy()
    A.append(w[2:4]); V.append(x[[icep.U, icep.VV]]); O.append(x[:5].sum(0))
A, V, O = np.stack(A), np.stack(V), np.stack(O); print("atm records", tuple(data.atm9[2004].shape), "wind rms", np.sqrt((A ** 2).mean()), "ice speed rms", np.sqrt((V ** 2).mean()))
R_ = np.stack([np.cos(th) * A[:, 0] + np.sin(th) * A[:, 1], -np.sin(th) * A[:, 0] + np.cos(th) * A[:, 1]], 1)
for n, r in {"299": [299], "290-298": range(290, 299), "280-289": range(280, 290), "260-279": range(260, 280), "240-259": range(240, 260), "0-39": range(40)}.items():
    q = np.isin(J, list(r)) & np.isfinite(th); m = (O[:, q] > 0.8) & (np.abs(V[:, :, q]).sum(1) > 0.02) ; out = []
    for W in (A, R_):     # complex correlation: magnitude and turning angle
        z = (W[:, 0, q] + 1j * W[:, 1, q])[m]; v = (V[:, 0, q] + 1j * V[:, 1, q])[m]; c_ = (np.conj(z) * v).sum() / np.sqrt((abs(z) ** 2).sum() * (abs(v) ** 2).sum()); out.append(f"{abs(c_):.2f} turned {np.degrees(np.angle(c_)):+.0f} deg")
    print(f"rows {n}: grid angle median |{np.degrees(np.median(np.abs(th[q]))):.0f}| deg; ice drift with the wind as given: {out[0]}; rotated to the grid: {out[1]} ({m.sum()} samples)")
G = lambda v: (lambda g: (g.__setitem__(cells, v), g.reshape(300, 360))[1])(np.zeros(300 * 360)); i = np.arange(360)
for nm, W in (("as given", A), ("rotated", R_)):
    for k in (0, 1):
        f = [G(np.nan_to_num(W[t, k])) for t in range(len(W))]; top = np.stack([g[299] for g in f]); mir = top[:, 359 - i]; ok = (top != 0) & (mir != 0)
        print(nm, "uv"[k], f"top row minus mirror {np.sqrt(((top - mir)[ok] ** 2).mean() / (top[ok] ** 2).mean()):.2f}, plus mirror {np.sqrt(((top + mir)[ok] ** 2).mean() / (top[ok] ** 2).mean()):.2f}")
