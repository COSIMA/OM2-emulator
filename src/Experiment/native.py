"""
The native emulator: ACCESS-OM2's ocean replaced at its own 1.5-hourly step, trained while the rerun is running.

ACCESS-OM2 (1 deg, cycle 6's config) steps its ocean, its sea ice and their coupling every 5400 s, 16 times a day.
The rerun saves, from 1970, every field the ocean exchanges, at every step (the Ocean emulator session's spec). The
native emulator mimics the model step for step:

    the state      at the end of every step: column heat and salt content, SST, SSS, surface u, v
    the coupler    every step, on the emulator's state at the end of the step before, exactly as libaccessom2 and
                   CICE feed MOM: the JRA55-do record of the step (libaccessom2 HOLDS each 3-hourly record over both
                   1.5-h steps it covers: step k of a day takes the day's record k // 2, see jra_record), the sea ice
                   of the step, MOM's salinity restoring
    the columns    in flux form, X(s) = X(s-1) + dt F(s) + transport, dt = 5400 s (STEP_SECONDS): F(s) is the heat
                   or salt flux MOM applied in step s, so the ocean totals follow the fluxes exactly, step by step,
                   as they do in ACCESS-OM2 (checked on the rerun's test output: the global heat content changes by
                   dt x the step's net_sfc_heating + frazil to 9e-5 rms). The second column is SALT content, the
                   quantity MOM conserves (freshwater content would need each column's mass, which MOM does not save
                   exactly).

The rerun's files (the Ocean emulator session's final table, tested on Jan 1959): outputNNN/ocean/
`ocean_step_snap__YYYY_MM.nc` (snapshots) and `ocean_step_flux__YYYY_MM.nc` (the step's fluxes, with `time_bounds`,
and aice: the ice fraction MOM received for the step; CICE's own per-step history ran its ranks out of memory). How
their stamps pair with the steps (`RERUN_NAMES`), measured on that test:
    snapshots       stamped at the end of a step, but holding the content at its START (the heat budget closes only
                    with that pairing): the state at the end of step k is the record stamped at the end of step k+1
    fluxes, aice    stamped at the step's centre
MOM's time axis is decoded proleptic Gregorian (decoded with its "GREGORIAN" attribute it is 2 days early).

The rerun's fields at the 1.5-h output frequency are one step each: a "mean" over the interval is the value applied
in that step. Averaged fields are stamped at the step's centre, snapshots at its end; records are matched to steps
by those stamps (`RerunYear`), not by their position, so it does not matter how they are grouped into files.

The data arrives a model year at a time (`watch_and_pull`), each year is turned into one memory-mappable file of
physical values (`ingest_year`), the normalisation is fitted once on the first `FIT_YEARS` and then frozen
(`fit_normalisation`), and every new year starts a training increment from the last checkpoint (`native_train.py`).

Grid: everything at the 69,809 ocean cells of the 300 x 360 grid (the monthly data's mask), as `daily.py`.
"""

import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .coupler import _records_sum, _records_sum_compiled, salinity_restoring

STEP_SECONDS = 5400.0
STEPS_PER_DAY = 16
DAY_SECONDS = 86400.0
CP0 = 3992.10322329649    # J/kg/K, MOM5's heat capacity (the monthly data's ocean_heat_content_2d)
RHO0 = 1035.0             # kg/m3, MOM5's Boussinesq reference density
S_REF = 35.0              # psu
GRAV = 9.80616            # m/s2, MOM5
SURFACE_STD_FLOOR = 0.5   # the surface std is never below this fraction of its annual rms (as daily.py)
FIT_YEARS = (1970, 1974)  # the normalisation is fitted on these and then frozen: the data arrives year by year
FIRST_YEAR = 1970

RERUN = Path(os.environ.get("OM2_ROOT", "/scratch/pawsey0364/txs156/OM2-emulator")) / "rerun"             # the 1.5-h output, one folder per year
NATIVE_CACHE = Path(os.environ.get("OM2_ROOT", "/scratch/pawsey0364/txs156/OM2-emulator")) / "native"     # ingested years, normalisation, runs
GADI_ARCHIVE = "txs156@gadi-dm.nci.org.au:/scratch/v46/txs156/access-om2/archive/1deg_jra55_iaf_omip2_cycle6_rerun"

STATE = ["ocean_heat_content_2d", "ocean_salt_content_2d", "sst", "sss", "u_surf", "v_surf"]
COLUMNS = [0, 1]
SURFACE = [2, 3, 4, 5]
FLUXES = ["heat", "freshwater", "tau_x", "tau_y", "salt"]   # W/m2, kg/m2/s, N/m2, N/m2, psu kg/m2/s: into the ocean
COLUMN_FLUXES = [0, 4]                                    # the fluxes of the two columns: heat, salt
SURFACE_FOR_COUPLER = [2, 4, 5, 3]                        # SST, u, v (the bulk formulae), SSS (the restoring)

# The rerun's variables: name in its files, and where the record of step k is stamped, in steps from the year's start
# (measured on the rerun's test output, see the module docstring).
SNAPSHOT, STEP_VALUE = 2.0, 0.5
# The rerun's last year: its last state would be stamped on 1 January of the next, which the rerun never reaches, so
# its last day is left out (ingested as 364 days).
LAST_RERUN_YEAR = 2018
RERUN_NAMES = {
    "temp_int_rhodz": ("temp_int_rhodz", SNAPSHOT, False),        # degC kg/m2 (Conservative temperature), double
    "salt_int_rhodz": ("salt_int_rhodz", SNAPSHOT, False),        # psu kg/m2, double
    "sst": ("surface_temp", SNAPSHOT, False),                     # K (Conservative temperature)
    "sss": ("surface_salt", SNAPSHOT, False),
    "usurf": ("usurf", SNAPSHOT, True),
    "vsurf": ("vsurf", SNAPSHOT, True),
    "sfc_hflux_coupler": ("sfc_hflux_coupler", STEP_VALUE, False),
    "sfc_hflux_pme": ("sfc_hflux_pme", STEP_VALUE, False),
    "sfc_hflux_from_runoff": ("sfc_hflux_from_runoff", STEP_VALUE, False),
    "frazil_3d_int_z": ("frazil_3d_int_z", STEP_VALUE, False),
    "pme_river": ("pme_river", STEP_VALUE, False),
    "sfc_salt_flux_coupler": ("sfc_salt_flux_coupler", STEP_VALUE, False),   # the ice's salt (kg/m2/s)
    "sfc_salt_flux_restore": ("sfc_salt_flux_restore", STEP_VALUE, False),
    "tau_x": ("tau_x", STEP_VALUE, True),
    "tau_y": ("tau_y", STEP_VALUE, True),
    "aice": ("aice", STEP_VALUE, False),                         # m2/m2, the fraction MOM received
}
# Only these files: the standard daily and monthly output next to them uses some of the same variable names.
STEP_FILES = ["ocean_step_snap__*.nc", "ocean_step_flux__*.nc"]
HEAT_PARTS = ["sfc_hflux_coupler", "sfc_hflux_pme", "sfc_hflux_from_runoff", "frazil_3d_int_z"]


# =========================================================================================================
# Time
# =========================================================================================================

def steps_in_year(year):
    return STEPS_PER_DAY * (366 if pd.Timestamp(year, 1, 1).is_leap_year else 365)


def ingested_steps(year):
    """Steps of a year in its ingested files: the whole year, but `LAST_RERUN_YEAR` a day short."""
    return steps_in_year(year) - (STEPS_PER_DAY if year == LAST_RERUN_YEAR else 0)


def year_start_step(year):
    """Global step index of a year's first step: steps since 1970-01-01 00:00 (every index below is global)."""
    return STEPS_PER_DAY * (pd.Timestamp(year, 1, 1) - pd.Timestamp(FIRST_YEAR, 1, 1)).days


def step_year(steps):
    """(..,) global steps -> their years (numpy)."""
    days = np.asarray(steps) // STEPS_PER_DAY
    return (np.datetime64(f"{FIRST_YEAR}-01-01") + days.astype("timedelta64[D]")).astype("datetime64[Y]").astype(int) + 1970


def jra_record(steps, month_starts):
    """
    The JRA55-do record libaccessom2 applies in each step: it holds each 3-hourly record over both 1.5-h steps it
    covers (2,920 forcing updates a year, at 00, 03, ... Z), so step k of a day takes the day's record k // 2.
    Returns (month index into the weather cache, record within that month), both like `steps`.

    `month_starts`: (M,) global step index of the first step of every month of the weather cache.
    """
    steps = torch.as_tensor(steps)
    month = torch.searchsorted(month_starts, steps, right=True) - 1
    return month, (steps - month_starts[month]) // 2


def basis(steps):
    """
    (.., `N_BASIS`) float64: the functions the normalisation's mean and variance are fitted with, at each step's centre:
    1, 3 annual harmonics, and 2 diurnal harmonics (UTC: each cell's own fit gives its local time) each modulated by
    1 and the first annual harmonic (the diurnal cycle of the heat flux is ~10 x larger in summer).
    """
    t = (torch.as_tensor(steps, dtype=torch.float64) + 0.5) * STEP_SECONDS / DAY_SECONDS    # days since 1970
    year = 2 * math.pi * t / 365.2425
    day = 2 * math.pi * t
    columns = [torch.ones_like(t)]
    for k in (1, 2, 3):
        columns += [torch.cos(k * year), torch.sin(k * year)]
    for k in (1, 2):
        for modulation in (torch.ones_like(t), torch.cos(year), torch.sin(year)):
            columns += [modulation * torch.cos(k * day), modulation * torch.sin(k * day)]
    return torch.stack(columns, dim=-1)


N_BASIS = 19


# =========================================================================================================
# Reading a year of the rerun
# =========================================================================================================

def u_to_t(field):
    """A u-cell field (..., H, W), NaN on land, averaged onto the t-cells: the mean of the defined corners among the
    four u-corners `(i, j)`, `(i-1, j)`, `(i, j-1)`, `(i-1, j-1)`, longitude periodic (as `om2_grid.regrid_u_to_t`)."""
    ne = field
    nw = np.roll(field, 1, axis=-1)
    south = lambda x: np.concatenate([np.full_like(x[..., :1, :], np.nan), x[..., :-1, :]], axis=-2)
    corners = np.stack([ne, nw, south(ne), south(nw)])
    count = np.isfinite(corners).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, np.nansum(corners, axis=0) / np.maximum(count, 1), np.nan).astype(field.dtype)


def _read(key, steps, where, opened):
    import netCDF4
    _, _, on_u = RERUN_NAMES[key]
    out = []
    runs = {}
    for k in steps:
        path, name, position = where[key][k]
        runs.setdefault((path, name), []).append(position)
    for (path, name), positions in runs.items():
        if path not in opened:
            opened[path] = netCDF4.Dataset(path)
            opened[path].set_auto_mask(False)
        var = opened[path][name]
        assert positions == list(range(positions[0], positions[-1] + 1))
        x = np.asarray(var[positions[0]:positions[-1] + 1])
        x = x.astype(np.float64 if x.dtype == np.float64 else np.float32)
        fill = getattr(var, "_FillValue", getattr(var, "missing_value", None))
        if fill is not None:
            x[x == x.dtype.type(fill)] = np.nan
        x[np.abs(x) > 1e19] = np.nan
        out.append(x)
    x = np.concatenate(out)
    return u_to_t(x) if on_u else x


# =========================================================================================================
# Worker pools: started fresh, and never left hanging
# =========================================================================================================
#
# Every pool of worker processes here is started with "spawn": each worker is a fresh Python, not a fork of the
# parent. A fork copies the parent's thread pools half-way through whatever they were doing; after the parent's own
# multi-threaded torch work, forked workers hung at 0 % CPU (the normalisation fit, December 2026) until the job's
# time limit. And every result is waited for with a time limit (map_watched): a pool that stops making progress
# raises an error, which ends the job, instead of idling until the wall-clock limit.

def worker_pool(n, initializer=None, initargs=()):
    import multiprocessing
    return multiprocessing.get_context("spawn").Pool(n, initializer, initargs)


def map_watched(pool, fn, jobs, timeout, label=""):
    """`pool.map(fn, jobs)`, in order, but raising TimeoutError if any result takes longer than `timeout` seconds after
    the one before it (a hung pool); with `label`, prints each result's arrival."""
    import time
    pending = [pool.apply_async(fn, (job,)) for job in jobs]
    results, start = [], time.time()
    for k, result in enumerate(pending):
        results.append(result.get(timeout=timeout))
        if label:
            print(f"{label}: {k + 1}/{len(jobs)} done at {time.time() - start:.0f} s", flush=True)
    return results


_WORKER = {}


def _init_worker(where):
    _WORKER["where"], _WORKER["open"] = where, {}


def _read_job(job):
    key, steps = job
    return _read(key, steps, _WORKER["where"], _WORKER["open"])


class RerunYear:
    """
    Every rerun variable of one year, step by step, from the netCDF files in `folders` (the year's, and the next
    year's if it has come: the snapshot that ends 31 December may be stamped there). Records are found by their time
    stamps: a step value of step k is stamped at its centre, a snapshot at its end. `LAST_RERUN_YEAR` lacks its last
    day (`n_steps` is a day short).
    """

    def __init__(self, year, folders):
        import netCDF4
        self.year = year
        self.n_steps = ingested_steps(year)
        start = pd.Timestamp(year, 1, 1)
        self.where = {}
        for folder in folders:
            for path in sorted(p for pattern in STEP_FILES for p in Path(folder).rglob(pattern)):
                with netCDF4.Dataset(path) as ds:
                    if "time" not in ds.variables:
                        continue
                    t = ds["time"]
                    when = netCDF4.num2date(t[:], t.units, "proleptic_gregorian",
                                            only_use_cftime_datetimes=False, only_use_python_datetimes=True)
                    steps_in = np.array([(pd.Timestamp(w) - start).total_seconds() / STEP_SECONDS for w in when])
                    for key, (name, stamp, _) in RERUN_NAMES.items():
                        if name in ds.variables and "time" in ds[name].dimensions:
                            step = np.round(steps_in - stamp).astype(int)
                            # snapshots from k = -1: the state at the start of the year (the step before the first)
                            keep = (step >= (-1 if stamp == SNAPSHOT else 0)) & (step < self.n_steps)
                            for k, position in zip(step[keep], np.flatnonzero(keep)):
                                self.where.setdefault(key, {})[int(k)] = (str(path), name, int(position))
        for key, (_, stamp, _) in RERUN_NAMES.items():
            found = len(self.where.get(key, {}))
            if found != self.n_steps + (stamp == SNAPSHOT):
                raise ValueError(f"{year} {RERUN_NAMES[key][0]}: {found} of {self.n_steps + (stamp == SNAPSHOT)} steps found")
        self._open = {}

    def read(self, key, steps):
        """(`len(steps)`, H, W) of `key` at the year's steps `steps` (consecutive), NaN on land, on the t-cells, in the
        file's own precision (`temp_int_rhodz` and `salt_int_rhodz` are float64: a step's change is below float32's)."""
        return _read(key, steps, self.where, self._open)

    def read_many(self, keys, steps, pool=None):
        """{key: `read(key, steps)`}, the keys decompressed in parallel by `pool` (each record is zlib-compressed on
        its own, and decompression is what an ingest spends its time on)."""
        if pool is None:
            return {key: self.read(key, steps) for key in keys}
        return dict(zip(keys, map_watched(pool, _read_job, [(key, list(steps)) for key in keys], timeout=900)))

    def close(self):
        for ds in self._open.values():
            ds.close()
        self._open = {}


def physical_steps(rerun, steps, ocean_cells, pool=None):
    """
    The state, the fluxes and the ice of consecutive steps of a `RerunYear` (step -1: the start of the year), at the
    ocean cells:
        state   (n, 6, N) float64  STATE at the end of each step (J/m2, psu kg/m2, degC, psu, m/s, m/s)
        fluxes  (n, 5, N) float64  FLUXES applied in each step: heat (the monthly data's total_surface_heat_flx),
                                   freshwater (pme_river), tau_x, tau_y, salt (1000 x the ice's and the restoring's)
        restoring (n, N)           the restoring's salt flux alone: the coupler recomputes it on the emulator's SSS
        aice (n, N)
    """
    keys = ["temp_int_rhodz", "salt_int_rhodz", "sst", "sss", "usurf", "vsurf"]
    if steps[0] >= 0:
        keys += HEAT_PARTS + ["pme_river", "sfc_salt_flux_coupler", "sfc_salt_flux_restore", "tau_x", "tau_y", "aice"]
    raw = rerun.read_many(keys, steps, pool)
    read = lambda key: raw[key].reshape(len(steps), -1)[:, ocean_cells].astype(np.float64)
    sst = read("sst")
    # SST to degC if the files hold K; salt fluxes from kg to g of salt (psu kg/m2/s, the salt content's unit)
    state = np.stack([CP0 * read("temp_int_rhodz"), read("salt_int_rhodz"),
                      sst - 273.15 if np.nanmean(sst) > 100.0 else sst, read("sss"), read("usurf"), read("vsurf")], axis=1)
    out = {"state": state}
    if steps[0] >= 0:
        restoring = 1000.0 * read("sfc_salt_flux_restore")
        out["fluxes"] = np.stack([sum(read(key) for key in HEAT_PARTS), read("pme_river"), read("tau_x"), read("tau_y"),
                                  1000.0 * read("sfc_salt_flux_coupler") + restoring], axis=1)
        out["restoring"] = restoring
        out["aice"] = np.clip(np.nan_to_num(read("aice")), 0.0, 1.0)
    for name in ("state", "fluxes"):
        if name in out and not np.isfinite(out[name]).all():
            raise ValueError(f"{rerun.year} {name}: {(~np.isfinite(out[name])).sum()} missing values at ocean cells")
    return out


# =========================================================================================================
# Ingest: one year -> one memory-mappable file
# =========================================================================================================

class Grid:
    """The shared grid: ocean cells (the monthly data's mask), cell areas, the weather cache and MOM's restoring
    target, loaded once."""

    def __init__(self, monthly_path, weather_path, restore_target_path):
        import xarray as xr
        monthly = xr.open_dataset(monthly_path)
        first = monthly["total_surface_heat_flx"].isel(time=0).values
        self.mask = np.isfinite(first)
        self.ocean_cells = np.flatnonzero(self.mask.ravel())
        area = monthly["area_t"].isel(time=0).values if "time" in monthly["area_t"].dims else monthly["area_t"].values
        self.area = (np.nan_to_num(area).astype(np.float64) * self.mask).ravel()[self.ocean_cells]
        self.latitude, self.longitude = monthly["yt_ocean"].values, monthly["xt_ocean"].values
        saved = torch.load(weather_path, weights_only=False, mmap=True)
        self.weather = saved["atmosphere"]                       # (M, 5, 248, N) float16, memory-mapped
        # MOM's monthly-mean top-cell rho_dzt from cycle 6 (the rerun reproduces it): the restoring's mass. Within a
        # month it varies by 0.12 % rms (the rerun's test output), and the coupler's rest makes the restoring on
        # ACCESS-OM2's own SSS exactly MOM's anyway.
        self.top_cell_mass = saved["top_cell_mass"]              # (M, N)
        self.month_starts = torch.tensor([year_start_step(int(m[:4])) + STEPS_PER_DAY *
                                          (pd.Timestamp(m + "-01") - pd.Timestamp(int(m[:4]), 1, 1)).days
                                          for m in saved["months"]])
        woa = xr.open_dataset(restore_target_path, decode_times=False)["salt"].values
        self.restore_target = np.nan_to_num(woa).reshape(12, -1)[:, self.ocean_cells].astype(np.float32)   # (12, N)

    def restoring_target(self, steps):
        """(`len(steps)`, N): MOM's monthly target interpolated linearly between mid-months to each step's centre."""
        centre = np.datetime64(f"{FIRST_YEAR}-01-01T00:00", "s") + ((np.asarray(steps) + 0.5) * STEP_SECONDS).astype("timedelta64[s]")
        months = np.arange(np.datetime64(f"{FIRST_YEAR - 1}-12", "M"), np.datetime64("2020-01", "M"))
        starts = months.astype("datetime64[s]")
        middles = starts + ((months + 1).astype("datetime64[s]") - starts) / 2
        after = np.searchsorted(middles, centre, side="right")
        w = ((centre - middles[after - 1]) / (middles[after] - middles[after - 1])).astype(np.float32)[:, None]
        month_of_year = lambda k: (months[k].astype(int) % 12)
        return ((1 - w) * self.restore_target[month_of_year(after - 1)] + w * self.restore_target[month_of_year(after)]).astype(np.float32)


def native_open_ocean_fluxes(records, open_water, surface):
    """
    `coupler.open_ocean_fluxes` on one JRA55-do record per row, times the open-water fraction: (B, 4, cells) heat,
    freshwater, `tau_x`, `tau_y` into the ocean. records (B, 5, cells) float16 as the weather cache stores them;
    `open_water` (B, cells); surface (B, 3, cells) SST (K), u, v (m/s).
    """
    valid = torch.ones(records.shape[0], 1, device=surface.device)
    records_sum = _records_sum_compiled if surface.is_cuda else _records_sum
    sst, u_ocean, v_ocean = (surface[:, k, None] for k in range(3))
    with torch.autocast(device_type=surface.device.type, enabled=False):
        total = records_sum(records[:, :, None], valid, sst, u_ocean, v_ocean)
    return total * open_water[:, None]


def step_top_cell_mass(grid, steps):
    """(`len(steps)`, N): the month's top-cell mass of each step."""
    month = torch.searchsorted(grid.month_starts, torch.as_tensor(steps).contiguous(), right=True) - 1
    return torch.as_tensor(grid.top_cell_mass)[month].float()


def step_records(weather, month_starts, steps):
    """(`len(steps)`, 5, N) float16: the JRA55-do record applied in each step (`jra_record`), from the weather cache."""
    month, record = jra_record(torch.as_tensor(steps), month_starts)
    return torch.stack([weather[m, :, r] for m, r in zip(month.tolist(), record.tolist())])


@torch.no_grad()
def ingest_year(year, grid, out_dir=NATIVE_CACHE, device="cuda", chunk=16 * 8):
    """
    One rerun year -> `out_dir/year_YYYY.pt` (`torch.save`, memory-mappable), all at the ocean cells, physical units:
        state     (S, 6, N) float64  STATE at the end of every step (S = steps in the year, a day fewer in
                                     LAST_RERUN_YEAR); start (6, N): at its start
        coupled   (S, 5, N) float32  the fluxes MOM applied in every step: what the coupler gives on ACCESS-OM2's state
        rest      (S, 5, N) float32  coupled - B(ACCESS-OM2's state at the end of the step before) - R(its SSS then):
                                     the coupler adds B and R of the emulator's own state to it (NativeCoupler)
        aice      (S, N) float32
        daily     (days, 6, N) float64  the daily means of the state (the network's 60-day memory, NativeMemory)
        first_step               the year's first global step
    The state is float64: a column's step change is ~1e-6 of its content, below float32's resolution.
    Checks the budget: the ocean total of each column changes by exactly what its flux put in, every step.
    """
    folders = [RERUN / str(year)] + ([RERUN / str(year + 1)] if (RERUN / str(year + 1)).exists() else [])
    rerun = RerunYear(year, folders)
    workers = worker_pool(min(16, len(os.sched_getaffinity(0))), _init_worker, (rerun.where,))
    S, N = rerun.n_steps, len(grid.ocean_cells)
    first_step = year_start_step(year)
    out = {"state": torch.empty(S, 6, N, dtype=torch.float64), "coupled": torch.empty(S, 5, N), "rest": torch.empty(S, 5, N),
           "aice": torch.empty(S, N)}
    previous = torch.from_numpy(physical_steps(rerun, [-1], grid.ocean_cells, workers)["state"][0])
    out["start"] = previous.clone()
    area = torch.as_tensor(grid.area, device=device)
    budget = []
    for k0 in range(0, S, chunk):
        steps = list(range(k0, min(k0 + chunk, S)))
        x = {name: torch.from_numpy(value) for name, value in physical_steps(rerun, steps, grid.ocean_cells, workers).items()}
        before = torch.cat([previous[None], x["state"][:-1]])
        g = torch.as_tensor(steps) + first_step
        records = step_records(grid.weather, grid.month_starts, g).to(device)
        surface = before[:, SURFACE_FOR_COUPLER].to(device).float()
        # the bulk formulae take SST in K (+ 273.15)
        bulk = native_open_ocean_fluxes(records, 1.0 - x["aice"].to(device).float(),
                                        torch.stack([surface[:, 0] + 273.15, surface[:, 1], surface[:, 2]], 1))
        ours = restoring_salt_flux(surface[:, 3], torch.from_numpy(grid.restoring_target(g.numpy())).to(device),
                                   step_top_cell_mass(grid, g).to(device), area)
        coupled = x["fluxes"].to(device)
        rest = coupled.clone()
        rest[:, :4] -= bulk.double()
        rest[:, 4] -= ours.double()
        sl = slice(steps[0], steps[-1] + 1)
        out["state"][sl], out["coupled"][sl], out["rest"][sl] = x["state"], x["fluxes"].float(), rest.float().cpu()
        out["aice"][sl] = x["aice"].float()
        weights = torch.from_numpy(grid.area)
        change = ((x["state"][:, :2] - before[:, :2]) * weights).sum(-1)
        put_in = STEP_SECONDS * (x["fluxes"][:, COLUMN_FLUXES] * weights).sum(-1)
        budget.append(torch.stack([change, put_in], -1))
        previous = x["state"][-1]
    rerun.close()
    workers.close()
    out["daily"] = out["state"].view(S // STEPS_PER_DAY, STEPS_PER_DAY, 6, N).mean(1)
    out["first_step"] = first_step
    b = torch.cat(budget)                                         # (S, 2 columns, change / put in)
    miss = ((b[..., 0] - b[..., 1]).pow(2).mean(0).sqrt() / b[..., 1].pow(2).mean(0).sqrt()).tolist()
    out["budget_miss"] = miss
    out_dir.mkdir(parents=True, exist_ok=True)
    # The compact copy training reads (native_pool.py), small enough for every training node's NVMe: the coupler's
    # per-step inputs and ACCESS-OM2's daily means (the loss's targets and the network's memory).
    # day_last2: the states at the end of each day's last two steps (a rollout started on the next day needs them).
    day_last2 = out["state"].view(S // STEPS_PER_DAY, STEPS_PER_DAY, 6, N)[:, -2:].reshape(S // STEPS_PER_DAY, 12, N)
    train = {"rest": out["rest"], "aice": out["aice"].half(), "daily": out["daily"].float(), "first_step": first_step,
             "day_last2": day_last2.float()}
    torch.save(train, str(out_dir / f"train_{year}.pt") + ".tmp")
    Path(str(out_dir / f"train_{year}.pt") + ".tmp").rename(out_dir / f"train_{year}.pt")
    torch.save(out, str(out_dir / f"year_{year}.pt") + ".tmp")
    Path(str(out_dir / f"year_{year}.pt") + ".tmp").rename(out_dir / f"year_{year}.pt")
    print(f"{year}: ingested {S} steps; budget rms(change - flux) / rms(flux): heat {miss[0]:.1e}, salt {miss[1]:.1e}",
          flush=True)
    return out


def restoring_salt_flux(sss, target, top_cell_mass, cell_area):
    """MOM's salinity restoring as the salt flux it is (psu kg/m2/s into the ocean): -S_REF x
    `coupler.salinity_restoring` (which gives it as the equivalent freshwater flux)."""
    return -S_REF * salinity_restoring(sss, target, top_cell_mass, cell_area)


# =========================================================================================================
# Normalisation: fitted on FIT_YEARS, then frozen
# =========================================================================================================

_FIT = {}


def _fit_year(job):
    """One year's least-squares sums (a worker of `fit_normalisation`): for the mean, the basis' Gram matrix and its
    products with the state and the fluxes; for the variance, its products with the squared anomalies from the mean
    fitted in the first pass (read from the file `means`; the workers are fresh processes, see `worker_pool`)."""
    year, cache, chunk, which, threads, means = job
    torch.set_num_threads(threads)
    if which != "mean" and _FIT.get("path") != means:
        _FIT.update(torch.load(means, weights_only=False), path=means)
    data = torch.load(cache / f"year_{year}.pt", weights_only=False, mmap=True)
    sums = None
    with torch.no_grad():
        for k0 in range(0, data["state"].shape[0], chunk):
            steps = torch.arange(k0, min(k0 + chunk, data["state"].shape[0]))
            b = basis(steps + data["first_step"])
            state, flux = data["state"][k0:k0 + len(steps)].double(), data["coupled"][k0:k0 + len(steps)].double()
            if which == "mean":
                parts = (b.T @ b, torch.einsum("sb,scn->bcn", b, state), torch.einsum("sb,scn->bcn", b, flux))
            else:
                state = state - torch.einsum("sb,bcn->scn", b, _FIT["state_mean"])
                flux = flux - torch.einsum("sb,bcn->scn", b, _FIT["flux_mean"])
                parts = (torch.einsum("sb,scn->bcn", b, state ** 2), torch.einsum("sb,scn->bcn", b, flux ** 2))
            sums = list(parts) if sums is None else [x + y for x, y in zip(sums, parts)]
    return sums


def fit_normalisation(grid, years=range(FIT_YEARS[0], FIT_YEARS[1] + 1), cache=NATIVE_CACHE, chunk=512):
    """
    Least-squares fits, per cell, of the mean and then the variance of the anomalies, on `basis()` (`N_BASIS` functions:
    the seasonal cycle, and the diurnal cycle modulated by the season), of the state and of the coupled fluxes, over
    `years`, on the CPU: one worker process per year reads and sums its year (reading /scratch is what takes the time:
    one process managed ~250 MB/s), and the sums are added. The first pass's means go to the workers by file. Saved
    to `cache/normalisation.pt`:
        state_mean, state_var   (N_BASIS, 6, N)  coefficients;  flux_mean (N_BASIS, 5, N)
        state_std_floor (6, N)  the std is never below it: the columns' std is constant (their annual rms), the
                                surface's floored at SURFACE_STD_FLOOR x its annual rms (as daily.py)
        flux_scale (5,)         one scale per flux: the area-weighted rms of its anomaly std
    """
    years = list(years)
    cpus = len(os.sched_getaffinity(0))
    workers = min(len(years), cpus)
    means = cache / "normalisation_first_pass.pt"
    jobs = lambda which: [(y, cache, chunk, which, max(1, cpus // workers), means) for y in years]
    add = lambda results: [sum(r[k] for r in results) for k in range(len(results[0]))]

    with worker_pool(workers) as pool:
        gram, rhs_state, rhs_flux = add(map_watched(pool, _fit_year, jobs("mean"), timeout=3600, label="normalisation, mean"))
    inverse = torch.linalg.inv(gram)
    state_mean = torch.einsum("ab,bcn->acn", inverse, rhs_state)
    flux_mean = torch.einsum("ab,bcn->acn", inverse, rhs_flux)

    torch.save({"state_mean": state_mean, "flux_mean": flux_mean}, means)
    with worker_pool(workers) as pool:
        rhs_state_var, rhs_flux_var = add(map_watched(pool, _fit_year, jobs("variance"), timeout=3600, label="normalisation, spread"))
    means.unlink()
    state_var = torch.einsum("ab,bcn->acn", inverse, rhs_state_var)
    flux_var = torch.einsum("ab,bcn->acn", inverse, rhs_flux_var)

    # Annual rms of the fitted std: the basis' constant term is the variance's mean over the year and the day.
    annual_state = state_var[0].clamp(min=0).sqrt()                                 # (6, N)
    floor = annual_state * SURFACE_STD_FLOOR
    floor[COLUMNS] = annual_state[COLUMNS]
    state_var[1:, COLUMNS] = 0.0                                                    # the columns: one std all year
    state_var[0, COLUMNS] = annual_state[COLUMNS] ** 2
    area = torch.as_tensor(grid.area)
    weight = area / area.sum()
    flux_scale = (flux_var[0].clamp(min=0) * weight).sum(-1).sqrt()                # (5,)
    saved = {"state_mean": state_mean.float(), "state_var": state_var.float(), "state_std_floor": floor.float(),
             "flux_mean": flux_mean.float(), "flux_scale": flux_scale.float(), "years": years}
    saved["tendency_std"] = fit_tendency_std(saved, grid, years, cache)
    torch.save(saved, cache / "normalisation.pt")
    return saved


def fit_tendency_std(saved, grid, years, cache=NATIVE_CACHE, blocks=8, length=128):
    """
    (6,) the ocean's (area-weighted) rms change of each variable's z-score in one 1.5-h step, over `blocks` stretches
    of `length` steps spread through each year: the size of the network's output (`NativeStep`). Without it the network
    has to learn changes of ~0.02 z (the columns, SST, SSS; u and v ~0.3) on an output whose natural size is 1, and
    its first updates make each step's change several times too big; 640 steps of that blew every 40-day rollout up.
    """
    norm = Normalisation(dict(saved, tendency_std=torch.ones(len(STATE))))
    weight = torch.as_tensor(grid.area, dtype=torch.float64)
    weight = weight / weight.sum()
    total, count = torch.zeros(len(STATE), dtype=torch.float64), 0
    for y in years:
        data = torch.load(cache / f"year_{y}.pt", weights_only=False, mmap=True)
        S = data["state"].shape[0]
        for k0 in torch.linspace(0, S - length - 1, blocks).long().tolist():
            steps = torch.arange(k0, k0 + length + 1) + data["first_step"]
            mean, std = norm.state(steps)
            z = (data["state"][k0:k0 + length + 1].double() - mean) / std
            total += ((z[1:] - z[:-1]) ** 2 * weight).sum(-1).sum(0)
            count += length
    return (total / count).sqrt().float()


class Normalisation(nn.Module):
    """
    The frozen normalisation on the GPU: mean and std of the state, mean of the coupled fluxes, at any steps, and the
    size of a step's change (`tendency_std`: the scale of the network's output, `NativeStep`). Always
    float64 and outside autocast: the heat content's mean is ~2e11 J/m2 (beyond float16), and the columns'
    climatological transport is the difference of two consecutive steps' means.
    """

    def __init__(self, saved):
        super().__init__()
        for name in ("state_mean", "state_var", "state_std_floor", "flux_mean", "flux_scale", "tendency_std"):
            self.register_buffer(name, saved[name].double().clone(), persistent=False)
        self._memo_steps, self._memo = None, {}

    def _remembered(self, kind, steps, offset, compute):
        """A step asks for the same steps' fields several times (coupler, surface, columns, memory: 13 float64
        einsums a step, 40% of a free run's GPU time): kept for the last `steps` tensor seen, by identity."""
        key = (steps, getattr(steps, "_version", None))
        if self._memo_steps is None or self._memo_steps[0] is not steps or self._memo_steps[1] != key[1]:
            self._memo_steps, self._memo = key, {}
        if (kind, offset) not in self._memo:
            self._memo[(kind, offset)] = compute(steps + offset if offset else steps)
        return self._memo[(kind, offset)]

    def state(self, steps, offset=0):
        """(B, 6, N) float64 mean and std at global steps (B,) + offset."""
        return self._remembered("state", steps, offset, self._state)

    def flux(self, steps, offset=0):
        return self._remembered("flux", steps, offset, self._flux)

    def _state(self, steps):
        with torch.autocast(device_type=self.state_mean.device.type, enabled=False):
            b = basis(steps).to(self.state_mean.device)
            mean = torch.einsum("sb,bcn->scn", b, self.state_mean)
            std = torch.einsum("sb,bcn->scn", b, self.state_var).clamp(min=0).sqrt()
            return mean, torch.maximum(std, self.state_std_floor)

    def _flux(self, steps):
        with torch.autocast(device_type=self.flux_mean.device.type, enabled=False):
            return torch.einsum("sb,bcn->scn", basis(steps).to(self.flux_mean.device), self.flux_mean)


# =========================================================================================================
# The coupler and the step
# =========================================================================================================

class NativeCoupler(nn.Module):
    """
    `coupler(latest_z, inputs)` -> (`forcing_z`, fluxes): every step, as ACCESS-OM2's coupling does,
        heat, freshwater, tau = rest(s) + B(the emulator's state at the end of s-1, JRA record of s) (1 - aice(s))
        salt                  = rest(s) + R(the emulator's SSS at the end of s-1)
    `rest(s)` is ACCESS-OM2's flux of step s minus B and R on ACCESS-OM2's own state at the end of s-1 (`ingest_year`),
    so on ACCESS-OM2's own state the coupled flux is exactly the flux MOM applied. B is the open-ocean bulk formulae
    (`coupler.open_ocean_fluxes`) on the step's JRA55-do record, R MOM's salinity restoring as a salt flux. The salt
    flux's other part, the ice's, is ACCESS-OM2's, prescribed with the ice.

        latest_z  (B, 6, H, W) the emulator's state (z-scores) at the end of step s-1
        inputs    the step's inputs ({"steps" (B,) global steps s, "records" (B, 5, N), "rest" (B, 5, N), "aice",
                  "top_cell_mass", "restoring_target" (B, N)}: StepData.inputs)
        forcing_z (B, 5, H, W) the network's forcing input;  fluxes (B, 5, N) FLUXES, physical, at the ocean cells
    """

    def __init__(self, grid, normalisation, device):
        super().__init__()
        self.normalisation = normalisation
        self.grid_shape = grid.mask.shape
        self.register_buffer("ocean_index", torch.from_numpy(grid.ocean_cells).long().to(device), persistent=False)
        self.register_buffer("cell_area", torch.from_numpy(grid.area).to(device), persistent=False)
        self.register_buffer("mask", torch.from_numpy(grid.mask.astype(np.float32)).to(device), persistent=False)

    def at_ocean(self, x):
        return x.flatten(2).index_select(-1, self.ocean_index)

    def to_grid(self, x):
        full = x.new_zeros(x.shape[0], x.shape[1], self.grid_shape[0] * self.grid_shape[1])
        return full.index_copy(-1, self.ocean_index, x).view(x.shape[0], x.shape[1], *self.grid_shape)

    def physical(self, z, steps, offset=0):
        mean, std = self.normalisation.state(steps, offset)
        return z * std + mean

    def forward(self, latest_z, inputs):
        steps = inputs["steps"]
        surface = self.physical(self.at_ocean(latest_z).double(), steps, -1)[:, SURFACE_FOR_COUPLER].float()
        # the bulk formulae take SST in K (+ 273.15)
        bulk = native_open_ocean_fluxes(inputs["records"], 1.0 - inputs["aice"].float(),
                                        torch.stack([surface[:, 0] + 273.15, surface[:, 1], surface[:, 2]], 1))
        restoring = restoring_salt_flux(surface[:, 3], inputs["restoring_target"].float(), inputs["top_cell_mass"].float(),
                                        self.cell_area)
        fluxes = inputs["rest"].float() + torch.cat([bulk, restoring[:, None]], 1)
        forcing = (fluxes - self.normalisation.flux(steps)) / self.normalisation.flux_scale[None, :, None]
        return self.to_grid(forcing.float()), fluxes


MOUTH_FLUX = 1000.0      # W/m2: a fitted daily-mean heat flux beyond this, at any time of 1970-1980, is a river's runoff


def river_mouths(coupler):
    """(N,) bool: the cells where the fitted daily-mean heat flux (`Normalisation.flux` without its diurnal terms)
    passes `MOUTH_FLUX` at any time of `FIRST_YEAR`-1980 (open-ocean fluxes stay within a few hundred W/m2), and their
    ocean neighbours (the 8 around them: the runoff lands in a neighbouring cell some years). Longitude periodic."""
    steps = torch.arange(year_start_step(FIRST_YEAR), year_start_step(1981), 10 * STEPS_PER_DAY, device=coupler.mask.device)
    daily = basis(steps).to(coupler.normalisation.flux_mean)[:, :7]                 # the mean and 3 annual harmonics
    heat = torch.einsum("sb,bn->sn", daily, coupler.normalisation.flux_mean[:7, 0])
    near = coupler.to_grid((heat.abs().amax(0) > MOUTH_FLUX).float()[None, None])[0, 0]
    padded = torch.nn.functional.pad(near[None, None], (1, 1, 1, 1), mode="circular")[0, 0, :, :]
    padded[0], padded[-1] = 0, 0                                                     # no wrap north-south
    around = sum(padded[1 + di:padded.shape[0] - 1 + di, 1 + dj:padded.shape[1] - 1 + dj]
                 for di in (-1, 0, 1) for dj in (-1, 0, 1))
    return coupler.at_ocean((around > 0).float()[None, None])[0, 0] > 0


FREEZING_SLOPE = -0.054   # degC per psu: ACCESS-OM2's SST never goes below -0.054 SSS (1981, every 40th step: margin
                          # >= 0.0000 degC; under thick ice it sits on it), MOM's frazil and CICE's ktherm=1 freezing point
ICE_MARGIN = (0.5, 10.0)  # degC: under sea ice SST is at most 0.5 + 10 (1 - aice) above freezing (where aice >=
ICE_LIMIT_FROM = 0.05     # ICE_LIMIT_FROM). ACCESS-OM2 1971-1981, per step: above freezing by p99.99 0.28 at aice >= 0.995,
                          # 0.75 at 0.95-0.98, 1.7 at 0.7-0.85, 6.8 at 0.15-0.3 (research/ice_limit). Without it the
                          # emulator's SST warmed to +2 degC under full ice in Barrow Strait, lost ~150 W/m2 too much
                          # once the ice melted, and ran away by July 1982 (research/archipelago).
SURFACE_RANGE_PATH = NATIVE_CACHE / "surface_range.pt"   # per cell and calendar month, SST and SSS held within
                          # ACCESS-OM2's own range (1970-1980, at 1.5 h) widened by a margin (research/ice_limit/
                          # surface_range.py): without it the free runs' SST at the Niger delta drifted to 43 degC and
                          # its heat loss drained the column out of range by September 1982 (research/archipelago)
SURFACE_DEPTH_PATH = NATIVE_CACHE / "surface_depth.pt"   # per cell and calendar month, the depth h (m) over which a
                          # step's surface fluxes change SST and SSS (NativeStep): fitted from ACCESS-OM2's own steps,
                          # 1970-1980 (research/ice_limit/surface_depth.py), the step's SST change against its heat flux
                          # in open water (median r2 0.57; h median 13 m), bounded to SURFACE_DEPTH_RANGE
SURFACE_DEPTH_RANGE = (5.0, 500.0)
SURFACE_TIE_PATH = NATIVE_CACHE / "surface_tie.pt"   # per cell and calendar month, how ACCESS-OM2's SST follows its
                          # heat column (and SSS its salt column): the slope k of the 30-day change of SST on that of
                          # the column-mean temperature H / (rho0 cp D), and its r2 as the weight w (research/screen/
                          # tie_fit.py; r2 0.87 at 50-m cells, falling smoothly with depth to 0.23 below 1000 m)
SURFACE_TIE_DAYS = 30.0   # the time scale on which SST (SSS) is drawn to what its column implies
FACES = [6, 7]            # the network's outputs beyond the state: the north-face transports of heat and salt
NETWORK_OUTPUTS = len(STATE) + len(FACES)


class NativeNetwork(nn.Module):
    """
    network(prior, forcing_z, mask) -> (B, NETWORK_OUTPUTS, H, W) float32, the tendency network's raw output:
        SURFACE channels  each surface variable's change in the step, in units of tendency_std
        COLUMNS channels  the heat and salt transport across each cell's EAST face (NativeStep)
        FACES channels    the heat and salt transport across each cell's NORTH face
    The weights are named as models.ForwardEmulator's (tendency_network.*).
    """

    def __init__(self, tendency_network):
        super().__init__()
        self.tendency_network = tendency_network
        self.n_prognostic = len(STATE)

    def forward(self, prior, forcing, mask):
        x = torch.cat([prior, forcing], dim=1).contiguous(memory_format=torch.channels_last)
        mask = mask.to(device=x.device, dtype=x.dtype)[None, None]
        return self.tendency_network(x, mask).float()


def native_network(width_multiplier):
    """The native network at persistence (its last layer zero: no surface change, no transport beyond the
    climatology). Inputs 4 states x 6 + 5 forcings; widths as the monthly network's 16 physical inputs."""
    from Emulator import UNet
    unet = UNet(input_channel_count=4 * len(STATE) + len(FLUXES), output_channel_count=NETWORK_OUTPUTS,
                width_multiplier=width_multiplier, width_channel_count=16, vector_inputs=NETWORK_VECTOR_INPUTS,
                vector_outputs=NETWORK_VECTOR_OUTPUTS)
    with torch.no_grad():
        unet.dec3.conv.weight.zero_()
        unet.dec3.conv.bias.zero_()
    return NativeNetwork(unet).to(memory_format=torch.channels_last)


LIMIT_MARGIN = 0.0        # the transport limiter (FaceTransport.limit): a step's transport keeps each column's mean T and S
                          # within the range of its own and its neighbours' column means and surface values at the step
                          # before (widened by LIMIT_MARGIN x that range): a discrete maximum principle, as monotone
                          # transport schemes keep. ACCESS-OM2's own transport (its column change less surface flux and
                          # prescribed part) leaves it on ~2% of cell-steps, 2% of its transport (column means carry each
                          # column's vertical structure: research/limiter/truth_check.py); looser bounds that it keeps
                          # (its neighbours' range, widened by 1x: 1e-4) let a transport dipole drag them along, and the
                          # free runs blew up at the Ross Sea polynya all the same, the limiter in training or not
                          # (research/limiter, 2026-12-09); with this one an untrained network ran 10 years. With the
                          # cell's own mean in the range a margin > 0 ratchets (a cell at its own extreme creeps a margin
                          # further each step): keep it 0


def harmonic(a, b):
    """The harmonic mean of two non-negative scales, 0 where either is (land)."""
    return 2 * a * b / (a + b).clamp_min(1e-300)


class FaceTransport(nn.Module):
    """
    faces(east, north, cell_scale) -> (B, C, H, W) float64: the convergence in each cell of transports given across
    cell faces, so whatever leaves one ocean cell enters its neighbour and the ocean total is exactly 0, with no
    global correction.

        east, north (B, C, H, W)  the transport out of each cell across its east and north face, in units of the
                                  face's scale
        cell_scale  (B, C, H, W)  float64, each cell's scale (std x area x tendency_std: J or psu kg per unit
                                  output); a face's scale is the harmonic mean of its two cells', as a conservative
                                  scheme combines two unequal cells: it never exceeds twice the smaller one, so a
                                  large neighbour cannot move many of a small cell's std in a step (the arithmetic
                                  mean let it: the most-drifting cells of face_run's free runs had faces up to ~2-10x
                                  their own scale, research/screen/faces.py)

    Faces exist between ocean neighbours only (as NativeDissipation's): east-west (longitude periodic), north-south,
    and across the tripole fold, where the top row's cell i meets its mirror W - 1 - i; there each pair has two
    outputs (each cell's north face), and the pair's transport is half their difference, so it is the same seen from
    either side.
    """

    def __init__(self, mask):
        super().__init__()
        ocean = (torch.as_tensor(mask) > 0).double()
        W = ocean.shape[-1]
        assert W % 2 == 0, "no top-row cell is its own mirror"
        east = ocean * torch.roll(ocean, -1, -1)
        north = ocean * torch.roll(ocean, -1, -2)
        north[-1] = 0                                                            # the fold instead (below)
        self.register_buffer("east", east, persistent=False)
        self.register_buffer("north", north, persistent=False)
        self.register_buffer("fold", ocean[-1] * ocean[-1].flip(-1), persistent=False)
        self.register_buffer("mirror", torch.arange(W - 1, -1, -1), persistent=False)

    def forward(self, east, north, cell_scale):
        return self.converge(*self.transports(east, north, cell_scale))

    def transports(self, east, north, cell_scale):
        """The transports out of each cell across its east and north faces and across the fold (B, C, H, W), (B, C,
        H, W), (B, C, W), in units of cell_scale; positive from the cell to its neighbour."""
        east, north = east.double(), north.double()
        out_east = east * self.east * harmonic(cell_scale, torch.roll(cell_scale, -1, -1))
        out_north = north * self.north * harmonic(cell_scale, torch.roll(cell_scale, -1, -2))
        top, top_scale = north[:, :, -1], cell_scale[:, :, -1]
        out_fold = (0.5 * (top - top[:, :, self.mirror]) * self.fold
                    * harmonic(top_scale, top_scale[:, :, self.mirror]))
        return out_east, out_north, out_fold

    def converge(self, out_east, out_north, out_fold):
        convergence = torch.roll(out_east, 1, -1) - out_east + torch.roll(out_north, 1, -2) - out_north
        return torch.cat([convergence[:, :, :-1], (convergence[:, :, -1] - out_fold)[:, :, None]], 2)

    def neighbour_range(self, lo, hi):
        """(B, C, H, W) each cell's own range -> the range over its ocean neighbours (east, west, north, south,
        across the fold), not the cell itself: +inf, -inf where it has none."""
        out_lo, out_hi = torch.full_like(lo, float("inf")), torch.full_like(hi, float("-inf"))
        west = torch.roll(self.east, 1, -1) > 0
        south = torch.roll(self.north, 1, -2) > 0
        for shift, dim, face in ((-1, -1, self.east > 0), (1, -1, west), (-1, -2, self.north > 0), (1, -2, south)):
            out_lo = torch.where(face, torch.minimum(out_lo, torch.roll(lo, shift, dim)), out_lo)
            out_hi = torch.where(face, torch.maximum(out_hi, torch.roll(hi, shift, dim)), out_hi)
        fold = self.fold > 0
        # the fold row replaced, not written in place: maximum/minimum's backward keeps the row it read (an in-place
        # write broke backward under torch.compile)
        top_lo = torch.where(fold, torch.minimum(out_lo[:, :, -1], lo[:, :, -1][:, :, self.mirror]), out_lo[:, :, -1])
        top_hi = torch.where(fold, torch.maximum(out_hi[:, :, -1], hi[:, :, -1][:, :, self.mirror]), out_hi[:, :, -1])
        return (torch.cat([out_lo[:, :, :-1], top_lo[:, :, None]], 2),
                torch.cat([out_hi[:, :, :-1], top_hi[:, :, None]], 2))

    def limit(self, out_east, out_north, out_fold, room_up, room_down):
        """Flux-corrected transport (Zalesak 1979) with no low-order flux: each face's transport scaled by the largest
        factor in [0, 1] that keeps both its cells within the room they have (room_up, room_down (B, C, H, W) >= 0:
        how much the cell's content may still rise or fall, in the transports' units). Conservative: a face is scaled
        the same seen from either side. -> the limited transports and (B, C, H, W) bool, the cells trimmed."""
        pos = lambda x: x.clamp(min=0)
        neg = lambda x: (-x).clamp(min=0)
        incoming = torch.roll(pos(out_east), 1, -1) + neg(out_east) + torch.roll(pos(out_north), 1, -2) + neg(out_north)
        outgoing = pos(out_east) + torch.roll(neg(out_east), 1, -1) + pos(out_north) + torch.roll(neg(out_north), 1, -2)
        incoming[:, :, -1] += neg(out_fold)
        outgoing[:, :, -1] += pos(out_fold)
        one = torch.ones_like(room_up)
        over_up, over_down = incoming > room_up, outgoing > room_down       # the denominators only where used, so
        up = torch.where(over_up, room_up / torch.where(over_up, incoming, one), one)          # the gradient stays
        down = torch.where(over_down, room_down / torch.where(over_down, outgoing, one), one)  # finite where they're 0
        c_east = torch.where(out_east > 0, torch.minimum(down, torch.roll(up, -1, -1)), torch.minimum(up, torch.roll(down, -1, -1)))
        c_north = torch.where(out_north > 0, torch.minimum(down, torch.roll(up, -1, -2)), torch.minimum(up, torch.roll(down, -1, -2)))
        top_up, top_down = up[:, :, -1], down[:, :, -1]
        c_fold = torch.where(out_fold > 0, torch.minimum(top_down, top_up[:, :, self.mirror]),
                             torch.minimum(top_up, top_down[:, :, self.mirror]))
        return out_east * c_east, out_north * c_north, out_fold * c_fold, (up < 1) | (down < 1)


class NativeStep(nn.Module):
    """
    `step(prior, forcing_z, steps, fluxes, aice)` -> (B, 6, H, W): the state (z-scores) at the end of step s.
    fluxes: (B, 5, N) the coupled fluxes of the step (the coupler's `FLUXES`, physical); aice (B, N)
    ACCESS-OM2's ice fraction of the step (prescribed, as the coupler's).

    The surface: the latest state plus the network's change, the network's output in units of a typical step's
    change of each variable (`Normalisation.tendency_std`), plus the change the step's surface fluxes make over the
    depth h (`SURFACE_DEPTH_PATH`), from the fluxes' departure F' from their fitted mean: dt F' / (rho0 cp h) for SST,
    dt (F'_salt - SSS F'_freshwater) / (rho0 h) for SSS; drawn toward what the cell's column implies
    (`SURFACE_TIE_PATH`); held
    within ACCESS-OM2's range at the cell (`SURFACE_RANGE_PATH`), with the SST held at or above the freezing point of the
    step's SSS (`FREEZING_SLOPE` x SSS), as MOM's frazil holds it: without the limit the free runs' SST went up to
    2 degC below freezing north of Iceland and in the Nordic Seas (pilot 4), and the bulk formulae took ~17 TW too
    little heat out there (research/nordic_flux); and under sea ice at most `ICE_MARGIN` above it (see there). The
    columns, in flux form in physical units:
        X(s) = X(s-1) + dt F(s) + T_net + T_p - <T_p>,   dt = 5400 s (STEP_SECONDS)
    F(s) the coupled heat or salt flux of the step. `T_net` the network's transport: the convergence of its
    transports across cell faces (`FaceTransport`), so it only moves heat and salt between neighbours and its ocean
    total is exactly 0. A face's scale is `tendency_std` x the mean of its two cells' std x area, so a cell's change
    is of the size the network's output gave it as a cell field. `T_p` the prescribed part: the climatology (the
    change of the columns' fitted mean minus dt x the fitted mean flux: what balances the mean flux) and, at river
    mouths (`river_mouths`), the flux's departure from its fitted mean, -dt (F - `F_mean`), carried away as the river
    plume does in ACCESS-OM2: there the runoff's heat moves between neighbouring cells from year to year (at the
    Amazon in 1981, 82 W/m2 in June where 1970-1980 fit 2,387), a change of ~36x the network's output scale per step,
    so left in the column it drained it out of range (|z| 500 by day 164). <T_p> is `T_p`'s ocean (area-weighted)
    mean, spread uniformly, so the ocean totals change by exactly what the fluxes put in; it depends on the data only,
    never on the network. (When the network's transport was a cell field with its mean removed the same way, its net
    bias, -4,600 TW, -13 W/m2, about the same z everywhere, came back uniformly per m2: +165 TW into the Arctic, where
    the columns' std is ~7x smaller. That was the Arctic drift: research/teacher_forced.)

    prior (B, 4 x 6, H, W) the network's input state (`NativeMemory.prior`), `forcing_z` (B, 5, H, W), steps (B,).
    """

    def __init__(self, network, coupler):
        super().__init__()
        self.network = network                    # NativeNetwork
        self.coupler = coupler
        self.n_prognostic = network.n_prognostic
        self.faces = FaceTransport(coupler.mask.cpu())
        self.register_buffer("area_weight", (coupler.cell_area / coupler.cell_area.sum()).double(), persistent=False)
        self.register_buffer("mouth", river_mouths(coupler).double(), persistent=False)
        surface_range = torch.load(SURFACE_RANGE_PATH, weights_only=False)
        self.register_buffer("surface_lo", torch.as_tensor(surface_range["lo"]).double(), persistent=False)   # (12, 2, N)
        self.register_buffer("surface_hi", torch.as_tensor(surface_range["hi"]).double(), persistent=False)
        depth = torch.as_tensor(torch.load(SURFACE_DEPTH_PATH, weights_only=False)["h"]).double()       # (12, N)
        self.register_buffer("surface_depth", depth.clamp(*SURFACE_DEPTH_RANGE), persistent=False)
        tie = torch.load(SURFACE_TIE_PATH, weights_only=False)
        self.register_buffer("tie_k", torch.as_tensor(tie["k"]).double(), persistent=False)          # (12, 2, N)
        self.register_buffer("tie_w", torch.as_tensor(tie["w"]).double(), persistent=False)
        self.register_buffer("tie_depth", torch.as_tensor(tie["depth"]).double(), persistent=False)   # (N,) m
        # the limiter's column means: content / (rho0 [cp] D), D each cell's effective depth, its mean salt content
        # over a year (the normalisation's fit) / (rho0 x S_REF): the grid file's ht does not match the columns'
        # water on the shelves (ACCESS-OM2's salt / (rho0 ht) runs from 5 to 174 psu on 50 m cells: research/limiter)
        mean, _ = coupler.normalisation.state(torch.arange(0, 365 * STEPS_PER_DAY, STEPS_PER_DAY, device=coupler.cell_area.device)
                                              + year_start_step(1975))
        self.register_buffer("limit_depth", (mean[:, 1].mean(0) / (RHO0 * S_REF)).double(), persistent=False)        # (N,)
        self.register_buffer("trimmed", torch.zeros(2, len(coupler.ocean_index), dtype=torch.float64), persistent=False)
        self.trimmed_steps = 0     # cell-steps (per batch row) the limiter trimmed, since the counters were reset

    def forward(self, prior, forcing_z, steps, fluxes, aice):
        c = self.coupler
        latest = prior[:, -self.n_prognostic:]
        output = self.network(prior, forcing_z, c.mask)
        # the network's output in units of a typical step's change (tendency_std), not of the state's whole std
        scale = c.normalisation.tendency_std.to(latest.dtype)[None, :, None, None]
        stepped = latest + scale * output[:, :self.n_prognostic]
        mean_all, std_all = c.normalisation.state(steps)
        sst, sss = (c.at_ocean(stepped[:, [v]]).double()[:, 0] * std_all[:, v] + mean_all[:, v] for v in (2, 3))
        month = (torch.remainder(steps.double() / STEPS_PER_DAY, 365.2425) / (365.2425 / 12)).long().clamp(0, 11)
        # the step's surface fluxes' departure from their fitted mean acts on SST and SSS over the depth h
        # (SURFACE_DEPTH_PATH): more heat loss than usual cools the surface, so a too-warm SST loses heat and comes
        # back (without it the network alone decides, and at the Niger delta a warm SST kept losing ~150 W/m2 too
        # much until the column was out of range: research/archipelago). The mean flux is balanced by the ocean's
        # transports, as in the columns (left in, 100 W/m2 over 12 m warms SST 0.2 degC a day: the first pilot
        # epoch's day-40 validation 4.3, face_run's 0.97)
        h = self.surface_depth[month]                                                        # (B, N) m
        anomaly = fluxes.double() - c.normalisation.flux(steps).double()
        heat, freshwater, salt = (anomaly[:, k] for k in (0, 1, 4))
        sst = sst + STEP_SECONDS * heat / (RHO0 * CP0 * h)
        sss = sss + STEP_SECONDS * (salt - sss * freshwater) / (RHO0 * h)
        # the surface drawn to what its column implies (SURFACE_TIE_PATH): SST' -> k x the column-mean temperature
        # anomaly, at the rate w / SURFACE_TIE_DAYS (anomalies from the normalisation's fitted means). Closes the loop
        # column -> surface -> fluxes -> column, without which a column drifts unchecked where its std is small
        # (shallow shelves: research/screen)
        mean_b, std_b = c.normalisation.state(steps, -1)
        col_anomaly = c.at_ocean(latest[:, COLUMNS]).double() * std_b[:, COLUMNS].double()          # (B, 2, N) physical
        col_mean = col_anomaly / (RHO0 * self.tie_depth) * torch.tensor([1 / CP0, 1.0], dtype=torch.float64,
                                                                        device=col_anomaly.device)[None, :, None]
        k, rate = self.tie_k[month], self.tie_w[month] * (STEP_SECONDS / (SURFACE_TIE_DAYS * DAY_SECONDS))
        sst = sst + rate[:, 0] * (k[:, 0] * col_mean[:, 0] - (sst - mean_all[:, 2].double()))
        sss = sss + rate[:, 1] * (k[:, 1] * col_mean[:, 1] - (sss - mean_all[:, 3].double()))
        # SST and SSS within ACCESS-OM2's range at the cell in the calendar month (SURFACE_RANGE_PATH)
        lo, hi = self.surface_lo[month], self.surface_hi[month]                              # (B, 2, N)
        sst, sss = torch.clamp(sst, lo[:, 0], hi[:, 0]), torch.clamp(sss, lo[:, 1], hi[:, 1])
        # SST never below the freezing point of its SSS: MOM turns further heat loss into frazil (its heat is in the fluxes)
        sst = torch.maximum(sst, FREEZING_SLOPE * sss)
        # and under sea ice never far above it (ICE_MARGIN): MOM's ice holds it there
        aice = aice.double()
        ceiling = FREEZING_SLOPE * sss + ICE_MARGIN[0] + ICE_MARGIN[1] * (1 - aice)
        sst = torch.where(aice >= ICE_LIMIT_FROM, torch.minimum(sst, ceiling), sst)
        stepped = stepped.clone()
        stepped[:, 2:3] = c.to_grid(((sst - mean_all[:, 2]) / std_all[:, 2])[:, None].to(stepped.dtype))
        stepped[:, 3:4] = c.to_grid(((sss - mean_all[:, 3]) / std_all[:, 3])[:, None].to(stepped.dtype))
        mean, std = mean_all[:, COLUMNS].double(), std_all[:, COLUMNS].double()
        mean_before, std_before = (x[:, COLUMNS].double() for x in c.normalisation.state(steps, -1))
        fluxes = fluxes[:, COLUMN_FLUXES]
        flux_mean = c.normalisation.flux(steps)[:, COLUMN_FLUXES].double()
        prescribed = ((mean - mean_before - STEP_SECONDS * flux_mean)
                      - STEP_SECONDS * (fluxes.double() - flux_mean) * self.mouth)          # river mouths: carried away
        prescribed = prescribed - (prescribed * self.area_weight).sum(-1, keepdim=True)
        cell_scale = c.normalisation.tendency_std[COLUMNS].double()[None, :, None] * std * c.cell_area.double()
        before = c.at_ocean(latest[:, COLUMNS]).double() * std_before + mean_before                       # (B, 2, N) per m2
        rest = before + STEP_SECONDS * fluxes.double() + prescribed
        # the transport limiter (LIMIT_MARGIN): column means and surfaces at the step before, in degC and psu
        capacity = RHO0 * self.limit_depth * torch.tensor([CP0, 1.0], dtype=torch.float64, device=before.device)[:, None]   # (2, N)
        surface = (c.at_ocean(latest[:, [2, 3]]).double() * std_b[:, [2, 3]].double() + mean_b[:, [2, 3]].double())
        column_mean = before / capacity
        lo, hi = self.faces.neighbour_range(c.to_grid(torch.minimum(column_mean, surface)).double(),
                                            c.to_grid(torch.maximum(column_mean, surface)).double())
        lo = torch.minimum(c.at_ocean(lo), torch.minimum(column_mean, surface))      # and its own column mean and surface
        hi = torch.maximum(c.at_ocean(hi), torch.maximum(column_mean, surface))
        lo, hi = lo - LIMIT_MARGIN * (hi - lo), hi + LIMIT_MARGIN * (hi - lo)
        area = c.cell_area.double()
        room_up = c.to_grid(((hi * capacity - rest) * area).clamp(min=0)).double()
        room_down = c.to_grid(((rest - lo * capacity) * area).clamp(min=0)).double()
        out_east, out_north, out_fold, trimmed = self.faces.limit(
            *self.faces.transports(output[:, COLUMNS], output[:, FACES], c.to_grid(cell_scale)), room_up, room_down)
        with torch.no_grad():
            self.trimmed += c.at_ocean(trimmed.double()).sum(0)
            self.trimmed_steps += len(trimmed)
        network = c.at_ocean(self.faces.converge(out_east, out_north, out_fold)) / area
        column = rest + network
        out = stepped.clone()
        out[:, COLUMNS] = c.to_grid(((column - mean) / std).to(stepped.dtype))
        return out


# =========================================================================================================
# Memory: the last two steps and two 30-day means, as the monthly network's two months
# =========================================================================================================

MEMORY_BLOCK_DAYS = 30
MEMORY_DAYS = 2 * MEMORY_BLOCK_DAYS


class NativeMemory:
    """
    What the network sees of the past: the means of two 30-day blocks (the 60 whole days before the current one,
    oldest first) and the states at the end of the last two steps. Held as daily means: a 60-day ring (B, 60, 6, N)
    plus the current day's running sum, so a rollout keeps ~100 MB per row, not 960 steps. A day's mean is taken in
    physical units and normalised at midday, the same for ACCESS-OM2's days (`StepData.true_memory`) as for the
    emulator's. Every rollout starts at the start of a day and every row advances together, so a day ends for all
    rows at once.

        last2     (B, 12, H, W) z-scores at the end of steps s-2 and s-1
        ring      (B, 60, 6, N) daily-mean z-scores of the 60 days before the current day
        day_sum   (B, 6, N) physical sum of the current day's steps so far;  phase: steps of the day done (0..15)
    """

    def __init__(self, last2, ring, day_sum, phase):
        self.last2, self.ring, self.day_sum, self.phase = last2, ring, day_sum, phase

    def prior(self, to_grid):
        blocks = self.ring.unflatten(1, (2, MEMORY_BLOCK_DAYS)).mean(2)
        return torch.cat([to_grid(blocks[:, 0]), to_grid(blocks[:, 1]), self.last2], dim=1)

    def advance(self, new_z, steps, coupler):
        """The memory one step on: `new_z` (B, 6, H, W) the state at the end of global steps (B,). No gradient is kept
        in the ring."""
        last2 = torch.cat([self.last2[:, 6:], new_z.to(self.last2.dtype)], dim=1)
        day_sum = self.day_sum + coupler.physical(coupler.at_ocean(new_z.detach()).double(), steps)
        phase, ring = self.phase + 1, self.ring
        if phase == STEPS_PER_DAY:
            mean, std = coupler.normalisation.state(steps - STEPS_PER_DAY // 2)
            ring = torch.cat([ring[:, 1:], ((day_sum / STEPS_PER_DAY - mean) / std)[:, None].to(ring.dtype)], dim=1)
            day_sum, phase = torch.zeros_like(day_sum), 0
        return NativeMemory(last2, ring, day_sum, phase)

    def detach(self):
        return NativeMemory(self.last2.detach().clone(), self.ring, self.day_sum, self.phase)


# =========================================================================================================
# The data on disk, gathered per step
# =========================================================================================================

class StepData:
    """
    Every ingested year (memory-mapped: every process on a node shares one copy) and the grid's weather, gathered
    per step: true states (z-scores) and the coupler's inputs.
    """

    def __init__(self, years, grid, normalisation, cache=NATIVE_CACHE):
        self.years = {y: torch.load(cache / f"year_{y}.pt", weights_only=False, mmap=True) for y in years}
        self.grid, self.normalisation = grid, normalisation
        self._target_cache = {}

    def _where(self, steps):
        years = step_year(steps.numpy())
        return [(self.years[int(y)], int(s - self.years[int(y)]["first_step"])) for y, s in zip(years, steps.tolist())]

    def inputs(self, steps, device, pin=False):
        """The coupler's inputs of global steps (B,), on `device`."""
        where = self._where(steps)
        gathered = {name: torch.stack([data[name][k] for data, k in where]) for name in ("rest", "aice")}
        gathered["top_cell_mass"] = step_top_cell_mass(self.grid, steps)
        gathered["records"] = step_records(self.grid.weather, self.grid.month_starts, steps)
        gathered["restoring_target"] = torch.from_numpy(self.grid.restoring_target(steps.numpy()))
        out = {"steps": steps.to(device)}
        for name, value in gathered.items():
            out[name] = (value.pin_memory() if pin else value).to(device, non_blocking=pin)
        return out

    def truth(self, steps, device, pin=False):
        """(B, 6, N) physical states at the end of global steps (B,), on `device`."""
        x = torch.stack([data["state"][k] for data, k in self._where(steps)])
        return (x.pin_memory() if pin else x).to(device, non_blocking=pin)

    def true_memory(self, first_steps, device, to_grid, at_ocean):
        """`NativeMemory` of ACCESS-OM2 before each first step (B,), every one the first step of a day."""
        assert (first_steps % STEPS_PER_DAY == 0).all()
        ring = []
        for s in first_steps.tolist():
            days = s // STEPS_PER_DAY - MEMORY_DAYS + torch.arange(MEMORY_DAYS)
            rows = []
            for d in days.tolist():
                data, k = self._where(torch.tensor([d * STEPS_PER_DAY]))[0]
                rows.append(data["daily"][k // STEPS_PER_DAY])
            ring.append(torch.stack(rows))
        ring = torch.stack(ring).to(device)                                   # physical daily means
        # normalised at the same step as NativeMemory.advance: the day's last step - 8
        day_steps = (first_steps[:, None] // STEPS_PER_DAY - MEMORY_DAYS + torch.arange(MEMORY_DAYS)) * STEPS_PER_DAY + STEPS_PER_DAY // 2 - 1
        mean, std = self.normalisation.state(day_steps.flatten().to(device))
        ring = ((ring - mean.view(ring.shape)) / std.view(ring.shape)).float()
        last = torch.stack([first_steps - 2, first_steps - 1], 1).flatten()
        mean, std = self.normalisation.state(last.to(device))
        last2 = ((self.truth(last, device) - mean) / std).float().view(len(first_steps), 12, -1)
        return NativeMemory(to_grid(last2), ring, torch.zeros_like(ring[:, 0], dtype=torch.float64), 0)


class StepPrefetcher:
    """Gathers the inputs and the true states of the next steps on a background thread (pinned memory, a side
    stream), while the GPU works on the current ones. `request(steps (B, n))` then `get()` -> list of n dicts."""

    def __init__(self, data, device):
        import concurrent.futures
        self.data, self.device = data, torch.device(device)
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self.stream = torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None
        self.pending = None

    def _gather(self, steps):
        pin = self.stream is not None
        def one(column):
            inputs = self.data.inputs(column, self.device, pin)
            inputs["truth"] = self.data.truth(column, self.device, pin)
            return inputs
        if self.stream is None:
            return [one(c) for c in steps.T], None
        with torch.cuda.stream(self.stream):
            out = [one(c) for c in steps.T]
            return out, self.stream.record_event()

    def request(self, steps):
        self.pending = self.pool.submit(self._gather, steps.cpu())

    def get(self):
        out, ready = self.pending.result()
        self.pending = None
        if ready is not None:
            current = torch.cuda.current_stream(self.device)
            current.wait_event(ready)
            for inputs in out:
                for value in inputs.values():
                    value.record_stream(current)
        return out


# =========================================================================================================
# Persistent rollouts: the long horizons for the cost of the scored steps alone
# =========================================================================================================
#
# The monthly training reached long horizons by running up to 48 months without gradients before the scored ones.
# At 1.5 h that would be ~23,000 steps before every few scored ones. Instead each GPU keeps its training rollouts
# going from one update to the next: an update scores the next few steps of every rollout and keeps their end
# (without gradients) as the next update's start. A rollout's age, the days since it last started from ACCESS-OM2,
# grows every update until it reaches its own limit (drawn between 0 and the current maximum age when it starts);
# then it starts again from ACCESS-OM2 at the start of a random training day. All rows advance together, so they
# keep one phase of the day (NativeMemory): a rollout due to start again waits for the end of the day.

STATE_LIMIT = 500.0  # |z| beyond which a rollout counts as blown up. ACCESS-OM2's own states reach |z| ~ 50-80 (SST at
                     # the sea-ice edge, where the std is small; the columns as they drift), so this catches only blow-ups

# The free runs' grid-scale dissipation (NativeDissipation): one Laplacian step of this strength on the surface
# z-scores after every 1.5-h step (16 a day). From a sweep of 8 strengths (1981, the pilot's 1,200-update network, 8
# members each, with the river-mouth transport): below 1.6e-4 the run left range in September; from 1.6e-4 to 1.3e-3
# the error at month 12 fell from 0.82 to 0.49 degC (SST) and 0.73 to 0.31 psu (SSS), little more beyond; at 1.3e-3 a
# day of it changes ACCESS-OM2's own daily SST by 6% and SSS by 9% of their true day-to-day change, energy above 2,000
# km stays within 3% of ACCESS-OM2's, and the ensemble spread is ~2.7x smaller than at 1.6e-4. The columns are left
# alone: diffusing their z-scores would change their ocean totals. Training does not use it.
DISSIPATION = 1.3e-3
VECTORS = [4, 5]                                          # u, v: they change sign across the tripole fold
# The network's inputs that are grid components of vectors (its first layer flips them across the fold): u and v of
# each of the 4 prior states (NativeMemory.prior), then the wind stress among the forcings.
NETWORK_VECTOR_INPUTS = [6 * k + v for k in range(4) for v in VECTORS] + [24 + FLUXES.index("tau_x"), 24 + FLUXES.index("tau_y")]
# The network's outputs that are grid components of vectors (odd across the fold): the transports across the east faces
# (COLUMNS), the changes of u and v, and the transports across the north faces (FACES).
NETWORK_VECTOR_OUTPUTS = COLUMNS + VECTORS + FACES


class NativeDissipation(nn.Module):
    """
    `forward(z)` -> z + strength x L(z): one explicit diffusion step on (B, 6, H, W) z-scores, for the channels in
    `channels` (the rest returned unchanged).

    L exchanges between ocean neighbours only, so nothing crosses a coastline: east-west (longitude periodic),
    north-south, and across the tripole fold. Unlike `constraints.GridScaleDissipation`, which treats the fold as a
    wall, a cell (i) of the top row exchanges with its mirror (W - 1 - i), the neighbour MOM's fold condition gives
    it (on the 1 deg grid the pairs are <= 50 km apart, the row's own spacing 29-46 km); u and v change sign across
    the fold. The weights are symmetric, so the ocean sum of a scalar's z-scores is unchanged.
    """

    def __init__(self, mask, strength, channels=SURFACE, vectors=VECTORS):
        super().__init__()
        assert 0 <= strength < 0.1, "explicit diffusion over up to 5 neighbours is stable for strength < 0.1"
        self.strength = float(strength)
        ocean = (torch.as_tensor(mask) > 0).float()
        W = ocean.shape[-1]
        east = ocean * torch.roll(ocean, -1, -1)
        north = ocean * torch.roll(ocean, -1, -2)
        north[-1] = 0                                                            # the fold instead (below)
        self.register_buffer("mirror", torch.arange(W - 1, -1, -1), persistent=False)   # i -> W - 1 - i, top row
        self.register_buffer("fold", ocean[-1] * ocean[-1].flip(-1), persistent=False)
        self.register_buffer("east", east, persistent=False)
        self.register_buffer("north", north, persistent=False)
        self.register_buffer("ocean", ocean, persistent=False)
        sign = torch.ones(len(channels))
        sign[[channels.index(v) for v in vectors if v in channels]] = -1.0
        self.register_buffer("sign", sign[None, :, None], persistent=False)
        self.channels = list(channels)

    def laplacian(self, x):
        """L(x) for (B, len(channels), H, W) ocean-masked x: the sum over each cell's ocean neighbours of the
        neighbour's value minus its own (symmetric; eigenvalues of -L in [0, 8])."""
        flux_east = self.east * (torch.roll(x, -1, -1) - x)
        flux_north = self.north * (torch.roll(x, -1, -2) - x)
        change = flux_east - torch.roll(flux_east, 1, -1) + flux_north - torch.roll(flux_north, 1, -2)
        top = x[:, :, -1]
        change[:, :, -1] += self.fold * (self.sign * top[:, :, self.mirror] - top)
        return change

    def forward(self, z):
        x = z[:, self.channels].float() * self.ocean
        out = z.clone()
        out[:, self.channels] = (x + self.strength * self.laplacian(x)).to(z.dtype)
        return out


SCALE_LEVELS = 8          # the multiscale error's bands: 1, 2, 4, ... 64 cells, and coarser than 128 (one octave each)


class _Smooth(torch.autograd.Function):
    """(levels - 1) smoothings of x at once: sum_n c[l, n] T_n(A) x, A = -2 L / 8 - 1 (spectrum in [-1, 1]), by the
    Chebyshev recurrence (stable in float32). Each smoothing is symmetric, so the backward pass is the same operator
    applied to the incoming gradients (Clenshaw's recurrence, one per level folded into one), and no intermediate
    field is kept: memory is a few fields whatever the degree."""

    @staticmethod
    def forward(ctx, x, coefficients, laplacian):
        ctx.coefficients, ctx.laplacian = coefficients, laplacian
        A = lambda v: -0.25 * laplacian(v) - v
        t0, t1 = x, A(x)
        out = coefficients[:, 0, None, None, None, None] * t0 + coefficients[:, 1, None, None, None, None] * t1
        for n in range(2, coefficients.shape[1]):
            t0, t1 = t1, 2 * A(t1) - t0
            out = out + coefficients[:, n, None, None, None, None] * t1
        return out                                                        # (levels - 1, B, C, H, W)

    @staticmethod
    def backward(ctx, grad):
        c, laplacian = ctx.coefficients, ctx.laplacian
        A = lambda v: -0.25 * laplacian(v) - v
        a = lambda n: torch.einsum("l,lbchw->bchw", c[:, n], grad)          # sum_l c[l, n] g_l
        b1 = b2 = torch.zeros_like(grad[0])
        for n in range(c.shape[1] - 1, 0, -1):
            b1, b2 = a(n) + 2 * A(b1) - b2, b1
        return a(0) + A(b1) - b2, None, None


class MultiscaleError(nn.Module):
    """
    A DIAGNOSTIC, not a training loss: the error scale by scale. `forward(pred_t, target_t)` -> the mean over
    `SCALE_LEVELS` bands and the 6 variables of the band's area-weighted mean square error, each divided by
    ACCESS-OM2's own variance in that band (`calibrate`). The pointwise MSE weighs every scale by its share of the
    error; small-scale errors dominate it, and a slow large-scale bias (the native free runs' Arctic warming,
    ~6 W/m2 over 13 Mkm2; their salt moving to the Arctic) is a tiny share of it. Here each band is a z-score of its
    own, so a bias of 0.3 standard deviations at the basin scale counts as much as 0.3 at the grid scale. Bands and
    pointwise MSE share their minimum (no error), so nothing is over-constrained.

    The bands: the error e (z-scores, land 0) smoothed by Gaussians of width 2, 4, ... 128 cells (s_1 .. s_7; s_0 = e),
    band l = s_l - s_(l+1), the last band s_7 itself, so the bands add up to e. The smoothing is diffusion-based, as
    gcm-filters (Grooms et al. 2021, JAMES; its fixed-factor, grid-cell form): a Chebyshev polynomial in the
    grid's Laplacian (NativeDissipation.laplacian: ocean neighbours only, across the tripole fold, u and v changing
    sign there), so nothing crosses a coastline, fitted to exp(-k^2 w^2 / 24) (a Gaussian of the second moment of a
    w-cell box) and scaled to keep each basin's sum. All six smoothings share one recurrence: ~150 Laplacians a call.

    Tried as the training loss (2026-12-05) and not used: ACCESS-OM2's variance is ~10x smaller at the grid scale
    (band 0: 0.0055) than at basin scales (~0.06), so the per-band z-scores weight grid-scale error up and, on the
    900-update network's free-run errors, halved the coarsest band's share of the heat-column loss (18% -> 9% at month
    2) instead of raising it. The large-scale error is already 9-25% of the pointwise MSE. Kept to split errors by scale.

    calibrate(z) sets the band variances from ACCESS-OM2's daily z-scores (D, 6, H, W). Until then the band
    variances are 1. `terms` holds the sums of every (band, variable) term since the last reset_terms() (logging).
    """

    def __init__(self, mask, area, levels=SCALE_LEVELS, tolerance=1e-3):
        super().__init__()
        self.grid_operator = NativeDissipation(mask, 0.0, channels=list(range(6)))      # its Laplacian
        ocean = (torch.as_tensor(mask) > 0).float()
        weight = ocean * torch.as_tensor(area, dtype=torch.float32)
        self.register_buffer("ocean", ocean, persistent=False)
        self.register_buffer("weight", weight / weight.sum(), persistent=False)
        rows = []
        for w in 2.0 ** torch.arange(1, levels):
            rows.append(chebyshev_gaussian(float(w), tolerance))
        degree = max(len(r) for r in rows)
        self.register_buffer("coefficients", torch.tensor([r + [0.0] * (degree - len(r)) for r in rows]), persistent=False)
        self.register_buffer("band_variance", torch.ones(levels, 6), persistent=False)
        self.register_buffer("terms", torch.zeros(levels, 6, dtype=torch.float64), persistent=False)
        self.calls = 0

    def bands(self, e):
        """(B, 6, H, W) -> (levels, B, 6, H, W), adding up to e."""
        e = e.float() * self.ocean
        smooth = _Smooth.apply(e, self.coefficients, self.grid_operator.laplacian) * self.ocean
        s = torch.cat([e[None], smooth])
        return torch.cat([s[:-1] - s[1:], s[-1:]])

    @torch.no_grad()
    def calibrate(self, z):
        """Band variances of ACCESS-OM2's daily z-scores z (D, 6, H, W), in chunks."""
        total = torch.zeros_like(self.band_variance, dtype=torch.float64)
        for chunk in z.split(8):
            b = self.bands(chunk)
            total += ((b ** 2) * self.weight).sum((-2, -1)).sum(1).double()
        self.band_variance.copy_((total / len(z)).float())

    def reset_terms(self):
        self.terms.zero_()
        self.calls = 0

    def forward(self, *, pred_t, target_t, **_):
        b = self.bands(pred_t.float() - target_t.float())
        terms = ((b ** 2) * self.weight).sum((-2, -1)).mean(1) / self.band_variance     # (levels, 6)
        self.terms += terms.detach().double()
        self.calls += 1
        return terms.mean()


def chebyshev_gaussian(width, tolerance):
    """Chebyshev coefficients (in A = -2 L / 8 - 1) of the smoothing exp(-lambda width^2 / 24), lambda in [0, 8] the
    eigenvalues of -L: the lowest degree within `tolerance` everywhere, scaled to be exactly 1 at lambda = 0."""
    target = lambda x: np.exp(-(x + 1) * 4 * width ** 2 / 24)          # x = A's eigenvalue: lambda = 4 (x + 1)
    check = np.cos(np.linspace(0, np.pi, 4001))
    for degree in range(2, 2000):
        c = np.polynomial.chebyshev.chebinterpolate(target, degree)
        p = np.polynomial.chebyshev.chebval(check, c)
        if np.abs(p - target(check)).max() < tolerance:
            break
    c = c / np.polynomial.chebyshev.chebval(-1.0, c)                     # lambda = 0: A = -1
    return c.tolist()


class PersistentRollouts:
    """
    One GPU's training rollouts. `n_rollouts` x members rows (the members of a rollout share its steps).

        rollouts.memory                       where the next update starts (no gradients)
        rollouts.next_steps(n)                (rows, n) the global steps it predicts
        rollouts.carry_on(memory, n, max_age_steps, start_days)   keep its end; restart where due
    `start_days`: (D,) the global days (index of their first step / 16) a rollout may start on, with 60 days of memory
    and room for its steps before the training period ends.
    """

    def __init__(self, data, n_rollouts, members, device, to_grid, at_ocean, generator):
        self.data, self.n, self.members, self.device = data, n_rollouts, members, device
        self.to_grid, self.at_ocean, self.generator = to_grid, at_ocean, generator
        self.step = torch.zeros(n_rollouts, dtype=torch.long)     # the last step each rollout has reached
        self.age = torch.zeros(n_rollouts, dtype=torch.long)
        self.limit = torch.zeros(n_rollouts, dtype=torch.long)
        self.memory = None
        self.restarts = 0

    def start(self, start_days, max_age_steps):
        self._restart(torch.ones(self.n, dtype=torch.bool), start_days, max_age_steps)

    def _restart(self, which, start_days, max_age_steps):
        index = which.nonzero().flatten()
        if len(index) == 0:
            return
        days = start_days[torch.randint(len(start_days), (len(index),), generator=self.generator)]
        first = (days * STEPS_PER_DAY).repeat_interleave(self.members)
        fresh = self.data.true_memory(first, self.device, self.to_grid, self.at_ocean)
        if self.memory is None:
            self.memory = fresh
        else:
            rows = (index[:, None] * self.members + torch.arange(self.members)).flatten().to(self.device)
            self.memory.last2[rows] = fresh.last2.to(self.memory.last2.dtype)
            self.memory.ring[rows] = fresh.ring.to(self.memory.ring.dtype)
            self.memory.day_sum[rows] = 0.0
        self.step[index] = days * STEPS_PER_DAY - 1
        self.age[index] = 0
        self.limit[index] = torch.randint(max_age_steps + 1, (len(index),), generator=self.generator)
        self.restarts += len(index)

    def next_steps(self, n_steps):
        return (self.step[:, None] + 1 + torch.arange(n_steps)).repeat_interleave(self.members, dim=0)

    @torch.no_grad()
    def carry_on(self, memory, n_steps, max_age_steps, start_days, last_step, next_n):
        """Keep the end of an update. At the end of a day (all rows share its phase), start again every rollout past
        its age limit, about to pass `last_step`, or gone astray (non-finite, |z| > `STATE_LIMIT`); returns how many
        went astray."""
        self.memory = memory.detach()
        self.step += n_steps
        self.age += n_steps
        z = self.memory.last2.flatten(1).abs().amax(1).view(self.n, self.members).amax(1).cpu()
        astray = ~torch.isfinite(z) | (z > STATE_LIMIT)
        if self.memory.phase == 0:
            due = (self.age >= self.limit) | (self.step + next_n + STEPS_PER_DAY > last_step) | astray
            self._restart(due, start_days, max_age_steps)
        elif astray.any():
            # Cannot wait for the day's end: start those again now, and the day's phase restarts for every row.
            self._restart(torch.ones(self.n, dtype=torch.bool), start_days, max_age_steps)
            self.memory.phase = 0
        return int(astray.sum())


# =========================================================================================================
# Command line (jobs/native_pipeline.slurm)
# =========================================================================================================


def pending_years(rerun=RERUN, cache=NATIVE_CACHE):
    """Pulled years (`rerun/YYYY/.pulled`) not yet ingested, each once the next year has been pulled too: the state at
    the end of a year is the snapshot stamped 01:30 on 1 January of the next (`LAST_RERUN_YEAR` at once)."""
    pulled = {int(p.parent.name) for p in rerun.glob("*/.pulled")}
    return [y for y in sorted(pulled) if not (cache / f"year_{y}.pt").exists() and (y + 1 in pulled or y == LAST_RERUN_YEAR)]


if __name__ == "__main__":
    # python -m Experiment.native ingest   : ingest the earliest pending year, then fit the normalisation once FIT_YEARS are in
    import os
    import sys
    from .native_train import MONTHLY_PATH, RESTORE_TARGET_PATH, WEATHER_PATH
    grid = Grid(MONTHLY_PATH, WEATHER_PATH, RESTORE_TARGET_PATH)
    if sys.argv[1] == "fit":
        # python -m Experiment.native fit 1970 1980 : refit the normalisation on these (ingested) years, keeping the old
        # file. The normalisation should cover the training years: fitted on 1970-74 only, the columns' drift took
        # ACCESS-OM2's own z-scores past 50 by 1977.
        old = NATIVE_CACHE / "normalisation.pt"
        if old.exists():
            saved = torch.load(old, weights_only=False)
            old.rename(NATIVE_CACHE / f"normalisation_{saved['years'][0]}_{saved['years'][-1]}.pt")
        fit_normalisation(grid, years=range(int(sys.argv[2]), int(sys.argv[3]) + 1))
        print("normalisation fitted on", sys.argv[2], "-", sys.argv[3], flush=True)
        sys.exit(0)
    if sys.argv[1] == "tendency":
        # python -m Experiment.native tendency : add tendency_std to the current normalisation, on its own years
        saved = torch.load(NATIVE_CACHE / "normalisation.pt", weights_only=False)
        saved["tendency_std"] = fit_tendency_std(saved, grid, saved["years"])
        torch.save(saved, NATIVE_CACHE / "normalisation.pt")
        print("tendency_std", dict(zip(STATE, saved["tendency_std"].tolist())), flush=True)
        sys.exit(0)
    assert sys.argv[1:] == ["ingest"], "usage: python -m Experiment.native ingest | fit YEAR0 YEAR1 | tendency"
    # Up to SLURM_NTASKS years at once: each process takes the pending year of its own rank (on a GPU if it has one;
    # the pipeline runs on CPU nodes).
    rank = int(os.environ.get("SLURM_PROCID", 0))
    years = pending_years()
    if rank < len(years):
        device = "cpu"
        if torch.cuda.is_available():
            torch.cuda.set_device(int(os.environ.get("SLURM_LOCALID", 0)))
            device = "cuda"
        torch.set_num_threads(4)
        ingest_year(years[rank], grid, device=device)
    if rank != 0:
        sys.exit(0)
    if torch.distributed.is_available() and int(os.environ.get("SLURM_NTASKS", 1)) > 1:
        # rank 0 waits for the others' years before fitting the normalisation: their files appear when they finish
        import time
        waited = 0
        while any(not (NATIVE_CACHE / f"year_{y}.pt").exists() for y in years[:int(os.environ["SLURM_NTASKS"])]) and waited < 7200:
            time.sleep(10)
            waited += 10
    fit = [NATIVE_CACHE / f"year_{y}.pt" for y in range(FIT_YEARS[0], FIT_YEARS[1] + 1)]
    if not (NATIVE_CACHE / "normalisation.pt").exists() and all(p.exists() for p in fit):
        fit_normalisation(grid)
        print("normalisation fitted on", FIT_YEARS, "and frozen", flush=True)
