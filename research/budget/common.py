"""Shared: the region, and the step's split of a column change (as native.NativeStep): surface flux, the prescribed
part (the fitted mean's change less the mean flux, and the river mouths' flux), transport (the rest)."""
import sys
import numpy as np
import torch
import xarray as xr
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat
from Experiment import native_pool as pool

TERMS = ["surface_rest", "surface_bulk", "prescribed", "transport", "transport_unlimited"]   # per variable (heat, salt)


def region(ocean_cells, depth):
    """The Ross Sea shelf: south of 74S, 160E-155W, effective depth < 1500 m (the strict pilot's 1988-90 drift)."""
    with xr.open_dataset(pool.GRID_PATH) as g:
        lat = g["geolat_t"].values.ravel()[ocean_cells]
        lon = g["geolon_t"].values.ravel()[ocean_cells]
    lon360 = np.mod(lon, 360)
    sel = (lat <= -74) & (lon360 >= 160) & (lon360 <= 205) & (depth < 1500)
    return torch.tensor(sel), lat, lon


def prescribed(norm, steps, fluxes, mouth, area_weight):
    """(B, 2, N) the step's prescribed column change (J/m2, kg/m2) as NativeStep: fluxes (B, 2, N) its column fluxes."""
    mean, _ = norm.state(steps)
    mean_b, _ = norm.state(steps, -1)
    fm = norm.flux(steps)[:, nat.COLUMN_FLUXES].double()
    p = ((mean[:, nat.COLUMNS] - mean_b[:, nat.COLUMNS] - nat.STEP_SECONDS * fm)
         - nat.STEP_SECONDS * (fluxes.double() - fm) * mouth)
    return p - (p * area_weight).sum(-1, keepdim=True)
