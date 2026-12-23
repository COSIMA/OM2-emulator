"""the grid's angle (i direction from true east) at every ocean cell, from the cell centres' positions -> vbound/grid_angle.pt; and the open-water
stress formula's wind against the stress MOM got (on the grid's axes), by rows"""
import numpy as np, torch, netCDF4
from scipy.ndimage import distance_transform_edt
torch.Tensor.pin_memory = lambda self, *a, **k: self
import full; from full import T, nat, npl; from pathlib import Path
npl.WEATHER_PATH = Path("/scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt"); dev = torch.device("cpu")
grid, norm, step, ice, joint, losses, mask, area = full.build(dev); cells = grid.ocean_cells; J = cells // 360
with netCDF4.Dataset(T.ROOT / "rerun_step/output000/ocean/ocean_grid.nc") as g: la = np.ma.filled(g["geolat_t"][:].astype(float), np.nan); lo = np.ma.filled(g["geolon_t"][:].astype(float), np.nan)
a, o = np.deg2rad(la), np.deg2rad(lo); P = np.stack([np.cos(a) * np.cos(o), np.cos(a) * np.sin(o), np.sin(a)])
E_ = np.stack([-np.sin(o), np.cos(o), 0 * o]); N_ = np.stack([-np.sin(a) * np.cos(o), -np.sin(a) * np.sin(o), np.cos(a)])
fwd, bwd = np.roll(P, -1, 2) - P, P - np.roll(P, 1, 2)
up = np.concatenate([P[:, 1:] - P[:, :-1], np.full((3, 1, 360), np.nan)], 1); dn = np.concatenate([np.full((3, 1, 360), np.nan), P[:, 1:] - P[:, :-1]], 1)
def unit(d, turn):
    z = (d * E_).sum(0) + 1j * (d * N_).sum(0); return z / np.abs(z) * turn
Z = np.stack([unit(fwd + bwd, 1), unit(fwd, 1), unit(bwd, 1), unit(up + dn, -1j), unit(up, -1j), unit(dn, -1j)])
z = np.full((300, 360), np.nan + 0j)
for k in range(6): z = np.where(np.isnan(z), Z[k], z)
wet = np.zeros(108000, bool); wet[cells] = True; miss = np.isnan(z) & wet.reshape(300, 360); print("ocean cells", len(cells), "without an angle", int(miss.sum()))
idx = distance_transform_edt(np.isnan(z), return_distances=False, return_indices=True); z = z[tuple(idx)]
both = ~np.isnan(Z[0]) & ~np.isnan(Z[3]); dd = np.degrees(np.abs(np.angle(Z[0][both] / Z[3][both]))); print("i- and j-direction angles differ (deg): median %.2f, p99 %.2f, max %.2f" % (np.median(dd), np.percentile(dd, 99), dd.max()))
ang = np.angle(z).ravel()[cells]; print("max |angle| south of row 200 (deg)", np.degrees(np.abs(ang[J < 200])).max())
torch.save({"angle": torch.from_numpy(ang), "cells": torch.from_numpy(np.asarray(cells))}, "vbound/grid_angle.pt")
data = full.Data(range(2004, 2005), grid, norm, dev); h = data.day_host(torch.tensor([full.day_of("2004-08-20")])); print({k: tuple(v.shape) for k, v in h.items() if torch.is_tensor(v)})
r = h["records"][0].float().numpy(); w = h["atm9"][0, 1:].float().numpy(); r = r if r.shape[0] == 5 else r.transpose(1, 0, 2); c_, s_ = np.cos(ang), np.sin(ang)
for nm, q in (("rows 290-299", J >= 290), ("rows 100-200", (J >= 100) & (J <= 200))):
    g0 = w[:, 2][:, q] + 1j * w[:, 3][:, q]; g1 = g0 * np.exp(-1j * ang[q])
    for i in range(4):
        for j in range(i + 1, 5):
            v = r[i][:, q] + 1j * r[j][:, q]; cc = [abs((np.conj(x) * v).sum()) / np.sqrt((abs(x) ** 2).sum() * (abs(v) ** 2).sum()) * np.cos(np.angle((np.conj(x) * v).sum())) for x in (g0, g1)]
            if max(cc) > 0.95: print(nm, f"open-water record channels {i},{j}: match with the true east/north wind {cc[0]:.3f}, with the grid's axes {cc[1]:.3f}")
