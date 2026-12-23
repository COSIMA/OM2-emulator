"""Write notebooks/Ocean_Emulator_Daily.ipynb. The cells headed "IDENTICAL CODE EXISTS IN src/..." are cut verbatim
from src (by name, with ast) or from the CRPS notebook's verbatim cells, so re-running this keeps them in step."""
import ast
import json
from pathlib import Path

REPO = Path("/software/projects/pawsey0364/txs156/OM2-emulator")
SRC = REPO
crps = json.load(open(REPO / "notebooks" / "Ocean_Emulator_UNet_CRPS.ipynb"))["cells"]
crps_cell = lambda i: "".join(crps[i]["source"])


def cut(path, names):
    """The source of the top-level definitions/assignments `names` of a file, in file order, blank lines between."""
    text = (SRC / path).read_text()
    lines = text.splitlines()
    out, found = [], set()
    for node in ast.parse(text).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            name = node.name
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Tuple):
            name = ",".join(t.id for t in node.targets[0].elts)
        else:
            continue
        if name in names:
            start = (node.decorator_list[0].lineno if getattr(node, "decorator_list", None) else node.lineno) - 1
            # keep the comment lines directly above
            while start > 0 and lines[start - 1].startswith("#"):
                start -= 1
            out.append((node, "\n".join(lines[start:node.end_lineno])))
            found.add(name)
    missing = set(names) - found
    assert not missing, missing
    pieces = []
    for k, (node, s) in enumerate(out):
        block = isinstance(node, (ast.FunctionDef, ast.ClassDef))
        if k:
            prev_block = isinstance(out[k - 1][0], (ast.FunctionDef, ast.ClassDef))
            pieces.append("\n\n\n" if (block or prev_block) else "\n")
        pieces.append(s)
    return "".join(pieces) + "\n"


def header(path, names, extra=""):
    bar = "# " + "=" * 98
    return (f"{bar}\n# IDENTICAL CODE EXISTS IN {path}\n#   {', '.join(names)}\n"
            f"# Copied verbatim so the notebook shows everything it runs. Editing it here does NOT change src/\n"
            f"# (which the test suite checks).{extra}\n{bar}\n\n")


def verbatim(path, names, extra=""):
    return header(path, names, extra) + cut(path, names)


cells = []
md = lambda s: cells.append(("markdown", s.strip("\n")))
code = lambda s: cells.append(("code", s.strip("\n")))

# =====================================================================================================================
md(r"""
# Ocean emulator: daily step, flux form, CRPS ensemble

The monthly emulator (`Ocean_Emulator_UNet_CRPS.ipynb`) with a **one-day step**. It emulates ACCESS-OM2 (1°,
JRA55-do IAF cycle 6) and replaces only its ocean: the atmosphere is JRA55-do as prescribed to ACCESS-OM2, the sea
ice is ACCESS-OM2's, and the surface fluxes come from ACCESS-OM2's own coupler formulae applied to the emulator's
own surface, every day.

Why daily: the monthly step lags the surface the bulk formulae see by a month (the fluxes of month t+1 come from
the SST of month t), which costs −0.9 W/m² of heat and −7 kg/m²/yr of freshwater globally. With a daily step the
lag is a day.

What it predicts, every day, from the last two months (the means of two 30-day blocks, then the latest two days):

- **SST, SSS and the surface current** (u, v): daily z-scores, scored daily against ACCESS-OM2's daily means.
- **Column heat (OHC) and freshwater content**, in **flux form**: tomorrow's column = today's + the day's surface
  flux (from the coupler) + the network's lateral/vertical transport, with the transport's ocean mean taken out.
  The ocean totals then follow the surface fluxes exactly, every day, with no separate constraint. ACCESS-OM2 saves
  no daily 3-D fields, so the columns are scored only through their **monthly means**, against the monthly data.

Training (section 9):
1. **Stage 1, deterministic** (MSE + spectral). The network starts as **persistence** (last layer zero: tomorrow's
   anomaly = today's), and the rollouts start short: 1, 5, 15 scored days (surface only), then a whole month
   (surface daily + columns monthly), then a month after a free year. An untrained network's daily steps grow
   without bound within a month.
2. **Stage 2, CRPS ensemble** (CRPS + spectral, 4 members, noise channels), from stage 1's weights: a month
   scored after 0, 365, then 1,460 free days (the monthly training's 12 and 48 free months).

Tests: 2005–2018 coupled skill test (monthly means) and a 20-year RYF 1990–91 coupled control, for both networks.
""")

md("## 1. Setup")
setup = crps_cell(2)
setup = setup.replace("from torch.utils.checkpoint import checkpoint\n",
                      "from torch.utils.checkpoint import checkpoint\nfrom torch.utils.checkpoint import checkpoint as recompute_in_backward\n")
setup = setup.replace("# Standard Python\nimport os\n", "# Standard Python\nimport multiprocessing\nimport os\n")
setup = setup.replace("(the job script uses 2)", "(the job script uses 1)")
setup = setup.replace('print(f"torch {torch.__version__}', """# Both networks (16 and 20 input channels) and every batch size compile their own version of the UNet: more than
# torch.compile's default limit of 8, after which it quietly runs the network uncompiled.
torch._dynamo.config.recompile_limit = 64

print(f"torch {torch.__version__}""")
code(setup)

# =====================================================================================================================
md("## 2. Settings\n\nEvery setting is here.")
code(r'''
# ===================================== Data =========================================
DATA_DIR = Path("/software/projects/pawsey0364/txs156/OM2-emulator-data/data")
# The monthly data: the column heat and freshwater content (monthly means, the columns' only data), the ocean mask and
# the cell area, so the daily and monthly emulators share one grid.
MONTHLY_PATH = DATA_DIR / "1deg_ocean_heat_emulator_data_v5.nc"
GRID_PATH = DATA_DIR / "ocean_grid_10.nc"                          # cell-centre coordinates (spectral loss)
RESTORE_TARGET_PATH = DATA_DIR / "mom_inputs" / "salt_sfc_restore.nc"   # MOM's salinity restoring target (WOA13)
# The daily ACCESS-OM2 output (one file per year, 1970-2018) is in DAILY_DIR (section 3).

# The normalised daily data and the daily coupler's per-day inputs (~57 GB and ~20 GB), built once from the files above
# (sections 3 and 4), and the 3-hourly JRA55-do weather of every month at the ocean cells (~102 GB, built by the
# monthly notebooks). All memory-mapped. The job script copies them from /scratch (or Acacia) to the node's NVMe,
# which emulator_cache/ links to; run elsewhere, a missing daily cache is built here.
DAILY_FIELDS_FILE = DATA_DIR / "emulator_cache" / "daily_fields_v5.pt"
DAILY_COUPLER_FILE = DATA_DIR / "emulator_cache" / "daily_coupler_v4.pt"
WEATHER_FILE = DATA_DIR / "emulator_cache" / "coupler_weather_all_v1.pt"

# The state: every day, the model predicts all six from the two latest days.
PROGNOSTIC = ["ocean_heat_content_2d", "ocean_freshwater_content_2d", "sst", "sss", "u_surf", "v_surf"]
COLUMN_CHANNELS = [0, 1]          # the columns, in flux form, scored monthly
SURFACE_CHANNELS = [2, 3, 4, 5]   # the surface, scored daily
# The forcing the network reads: the coupler's fluxes of the day predicted.
FORCING = ["total_surface_heat_flx", "ocean_freshwater_flux", "tau_x", "tau_y"]

# ===================================== Dates ========================================
FIT_YEARS = (1970, 2000)            # the seasonal climatology (mean, std) is fitted over these years
TRAIN = ("1975-01", "2000-11")      # training samples are these months; up to 1,460 free days and 60 days of memory
                                    # come before each, so they start in 1975
VALID = ("2001-01", "2001-12")      # validation samples
TEST_START = "2005-02-01"           # skill test: from ACCESS-OM2's states of the two days before this one ...
TEST_END = "2018-12-31"             # ... predict every day up to this one
CONTROL_YEAR = ("1990-05-01", "1991-04-30")   # stability test: this year's atmosphere and ice (RYF 1990-91), repeated ...
CONTROL_YEARS = 20                  # ... this many times

# ==================================== Rollouts ======================================
N_PRIOR = 2          # the latest 2 days (d-1 and d). The code below assumes 2.
# Memory: the network also sees the means of the two 30-day blocks before them (MEMORY_DAYS = 60 days, section 5):
# the two months the monthly emulator sees, as 2 more states.
MONTH_DAYS = 31      # a "month" rollout: 31 scored days from the 1st of the sample's month, so they hold all of it
VALID_SCHEDULE = (0, MONTH_DAYS)   # validation: (free days, scored days), from the true state, every epoch

# ===================================== Model ========================================
WIDTH_MULTIPLIER = 4
SPECTRAL_WEIGHT = 2.0         # weight of the spectral loss (the main loss has weight 1)
SPECTRAL_BANDS_PER_DECADE = 8
COLUMN_WEIGHT = 1.0           # weight of the monthly column loss against the daily surface loss

# ================================= Free-running rollouts ============================
# One Laplacian diffusion step on the surface channels every day of a free run (the monthly notebooks use 0.04 per
# month; spread over ~30 daily steps that is ~0.0013 a day). A first guess: not tuned for the daily step. The columns
# are left alone (a diffusion step on their z-scores would change their ocean totals). Training does not use it.
DISSIPATION = 0.0013

# ==================================== Training ======================================
# A rollout schedule: {first epoch: (free days without gradient, scored days)}. Rollouts of fewer than 28 scored days
# start on a random day of the sample's month and score only the surface; MONTH_DAYS scored days start on its 1st
# and also score the columns' monthly mean.
# Long horizons come from the free days (no gradients: ~0.02 s a day), not from long scored windows (gradients:
# ~0.5 s a day): 365 and 1460 free days match the 12 and 48 free months of the monthly training.
# DRAWS: each training month is drawn this many times per epoch (from a different random day each time in the short
# rollouts), so an epoch is DRAWS x 311 months / batch updates (~97 in stage 1).
STAGE1_SCHEDULE = {0: (0, 1), 3: (0, 5), 5: (0, 15), 7: (0, MONTH_DAYS), 10: (365, MONTH_DAYS)}
STAGE1_EPOCHS = 14
STAGE1_DRAWS = 10
STAGE1_LR = 1e-4
STAGE1_BATCH = 32        # samples per batch, over all GPUs (4 per GPU on one node)

STAGE2_SCHEDULE = {0: (0, MONTH_DAYS), 3: (365, MONTH_DAYS), 8: (1460, MONTH_DAYS)}
STAGE2_EPOCHS = 15
STAGE2_DRAWS = 1
STAGE2_LR = 5e-5
STAGE2_INPUT_NOISE = 0.1   # z-scores, white, ocean only, on the state the network sees (as the monthly notebook)
STAGE2_BATCH = 8           # 8 samples x 4 members = 32 rollouts per batch
for batch in (STAGE1_BATCH, STAGE2_BATCH):
    assert batch % WORLD_SIZE == 0, "batches must split evenly over the GPUs"

# ==================================== Ensemble ======================================
NOISE_CHANNELS = 4
TRAIN_MEMBERS = 4
EVAL_MEMBERS = 10

SEED = int(os.environ.get("SEED", 42))

# ===================================== Outputs ======================================
RUN_DIR = REPO / "runs" / f"daily_crps_seed{SEED}"
FIG_DIR = REPO / "figures" / f"daily_crps_seed{SEED}"
FIG_DIR.mkdir(parents=True, exist_ok=True)
''')

# =====================================================================================================================
md(r"""
## 3. Data

ACCESS-OM2's daily output (cycle 6, 1970–2018), one file per year in `DAILY_DIR`, read once into one normalised
cache (all of it is in `build_daily_fields`'s docstring):

- **SST, SSS, the surface current**: ACCESS-OM2's daily means (the current averaged onto the t-cells).
- **Heat flux**: `sfc_hflux_coupler + sfc_hflux_pme + sfc_hflux_from_runoff + frazil_3d_int_z`, the monthly data's
  `total_surface_heat_flx`. ACCESS-OM2's daily global heat budget closes with it (3 % rms).
- **Freshwater flux**: `pme_river` minus the ice's salt flux as freshwater, rebuilt exactly from CICE's daily ice
  growth (`dvidtt`, ice salinity 5 psu).
- **Sea ice**: concentration and velocity, prescribed to the coupler.
- **Column contents**: monthly means only, laid on the days linearly between mid-months: they serve as a rollout's
  starting state; the loss compares only monthly means with the monthly data itself.

**z-scores**: `z = (x − mean) / std`, the mean and std a smooth seasonal cycle of every cell (3 annual harmonics,
fitted over 1970–2000; a raw daily climatology from 31 years is too noisy), tabulated on 366 days of the year
(1 March is always entry 60). Everything is kept at the 69,809 ocean cells only.
""")
code(verbatim("src/Experiment/daily.py",
              ["DAILY_DIR", "N_HARMONICS", "SURFACE_STD_FLOOR", "RHOI", "S_ICE", "S_REF", "DAY_SECONDS", "STATE", "COLUMNS", "SURFACE", "FLUXES",
               "HEAT_PARTS", "ice_salt_flux", "u_to_t", "t_to_u", "RHOW", "DRAGIO", "ice_ocean_stress", "day_of_year", "harmonics", "seasonal_climatology",
               "monthly_to_daily", "read_daily_year", "_read_job", "build_daily_fields"]))
code(r'''
if not DAILY_FIELDS_FILE.exists():
    print(f"Building {DAILY_FIELDS_FILE} from {DAILY_DIR} (~20 minutes)")
    if RANK == 0:
        build_daily_fields(MONTHLY_PATH, DAILY_FIELDS_FILE, years=range(1970, 2019), fit_years=FIT_YEARS, processes=16)
    else:
        raise RuntimeError("build the daily cache in one process first (run this notebook interactively)")

# Memory-mapped: every copy of the notebook on a node shares one copy in the page cache.
fields = torch.load(DAILY_FIELDS_FILE, weights_only=False, mmap=True)
assert fields["units"] and [fields["state_z"].shape[1]] == [len(PROGNOSTIC)]
state_z = fields["state_z"]                                    # (days, 6, cells) z-scores
dates = list(fields["dates"])                                  # "YYYY-MM-DD"
months = list(fields["months"])                                # "YYYY-MM"
day_index = {date: i for i, date in enumerate(dates)}
month_index = {month: i for i, month in enumerate(months)}
day_month = fields["day_month"]                                # each day's month
month_first_day = torch.searchsorted(day_month, torch.arange(len(months)))
month_length = torch.bincount(day_month, minlength=len(months))
mask = fields["mask"]                                          # (300, 360), 1 = ocean
area = fields["area"]                                          # (300, 360) m2, 0 on land
ocean_index = fields["ocean_index"]
H, W = mask.shape
print(f"{len(dates)} days ({dates[0]} .. {dates[-1]}), {len(months)} months, {len(ocean_index)} ocean cells")
for k, name in enumerate(PROGNOSTIC):
    z = state_z[::30, k]
    print(f"  {name:28s} z: mean {z.mean():+.3f}, std {z.std():.3f}")
''')

# =====================================================================================================================
md(r"""
## 4. The daily coupler

As the monthly coupler (`Ocean_Emulator_UNet_CRPS.ipynb`, section 5), with a one-day step. For day d+1, from the
emulator's surface of day d:

$$F = F_\text{OM2}(d{+}1) - B\big(\text{OM2's surface of } d{+}1\big) + B\big(\text{the emulator's surface}\big)
\;\;(+\,R(\text{SSS}) \text{ for freshwater})$$

- $B$: ACCESS-OM2's open-ocean bulk formulae (CICE's `ncar_ocean_fluxes`), averaged over the day's 8 three-hourly
  JRA55-do records, times the open-water fraction $1 - a_\text{ice}$. Its heat flux pulls a warm SST back, as in
  ACCESS-OM2.
- $R$: MOM's salinity restoring towards WOA13 (21.28 days over the top cell), interpolated to the day.
- **Wind stress**: $B$'s over open water, plus the stress ACCESS-OM2's ice put on ACCESS-OM2's ocean, prescribed
  with the ice: CICE's drag law $-a_\text{ice}\,\rho_w\,c_{io}\,|u_o - u_i|\,(u_o - u_i)$ ($c_{io}$ = 0.00536, cycle 6)
  on ACCESS-OM2's own daily ocean and ice velocities (it saves CICE's stress only monthly). On the emulator's own
  current the drag fed back on the network and ran away in the Kara Sea within days, because prescribed ice cannot be
  dragged along.

On ACCESS-OM2's own surface (lagged a day, as the emulator sees it) the coupled fluxes differ from ACCESS-OM2's by
−0.62 W/m² and −5.6 kg/m²/yr globally (−0.9 and −7 with the monthly step); the monthly means of the daily stress
match ACCESS-OM2's monthly stress with R² 0.995 (x) and 0.986 (y).
""")
code(verbatim("src/Experiment/coupler.py",
              ["ATMOSPHERE", "MAX_RECORDS", "RDGAS,RVGAS,CP_AIR,GRAV,VONKAR", "LVAP", "HLV_MOM", "SIGMA", "TFFRESH", "D622",
               "D378", "D608", "KAPPA", "GUST", "Z_REF", "SALT_RESTORE_TSCALE", "S_REF", "saturation_vapour_pressure",
               "salinity_restoring", "open_ocean_fluxes", "_records_sum", "_records_sum_compiled"]))
code(verbatim("src/Experiment/daily.py",
              ["RECORDS_PER_DAY", "_day_records", "daily_open_ocean_fluxes",
               "DailyCoupler", "build_daily_coupler_inputs"]))
code(r'''
# Positions of the surface variables the coupler reads: SST and the current for B, SSS for the restoring.
surface_channels = [PROGNOSTIC.index(v) for v in ("sst", "u_surf", "v_surf", "sss")]

saved_weather = torch.load(WEATHER_FILE, weights_only=False, mmap=True)
assert saved_weather["months"] == months, "weather cache is for other months"
weather = saved_weather["atmosphere"]          # (months, 5, 248 records, cells) float16, memory-mapped on the host

if not DAILY_COUPLER_FILE.exists():
    print(f"Building {DAILY_COUPLER_FILE} (~5 minutes on one GPU)")
    woa = np.nan_to_num(xr.open_dataset(RESTORE_TARGET_PATH, decode_times=False)["salt"].values).reshape(12, -1)[:, ocean_index.numpy()]
    build_daily_coupler_inputs(fields, weather, woa, saved_weather["top_cell_mass"].numpy(), DAILY_COUPLER_FILE, DEVICE,
                               surface_channels=surface_channels, fit_years=FIT_YEARS)
coupler_inputs = torch.load(DAILY_COUPLER_FILE, weights_only=False, mmap=True)
coupler = DailyCoupler(fields, coupler_inputs, weather, surface_channels, DEVICE)
print("forcing scale (W/m2, kg/m2/s, N/m2, N/m2):", [f"{s:.3g}" for s in coupler.forcing_scale.tolist()])

# Check: a year of fluxes from ACCESS-OM2's own surface of the day before (as the emulator will see it) against
# ACCESS-OM2's fluxes of the day: global means. The bias is the cost of the one-day lag.
check = torch.arange(day_index["2005-01-01"], day_index["2005-12-31"] + 1)
weight = coupler.cell_area / coupler.cell_area.sum()
bias = []
with torch.no_grad():
    for chunk in check.split(61):
        days = chunk.to(DEVICE)
        previous_surface = coupler.to_grid(state_z[chunk - 1].to(DEVICE).float())
        coupled = coupler.fluxes(previous_surface, days)[:, :2].double()
        true = fields["fluxes"][chunk].to(DEVICE).double()
        bias.append(((coupled - true) * weight).sum(-1))
bias = torch.cat(bias).mean(0)
print(f"2005, coupled minus ACCESS-OM2, global mean: heat {bias[0]:+.2f} W/m2, freshwater {bias[1] * 3.156e7:+.2f} kg/m2/yr")
''')

# =====================================================================================================================
md(r"""
## 5. The model

`ForwardEmulator` wraps the `UNet` as in the monthly notebooks: next state = latest state + UNet(state, the day's
coupled forcing[, noise]). The state it sees is the two months the monthly emulator sees, compactly: the means of
the two 30-day blocks before the latest two days, then those two days (`network_prior`; 4 states, 24 channels).
The UNet's widths are those of the monthly network (16 physical inputs), so it is the same size. `FluxFormStep` adds to each column the day's surface flux and the
**transport** $T = T_\text{clim} + L$, with its ocean mean removed:

$$X(d{+}1) = X(d) + 86400\,\tfrac12\big(F(d) + F(d{+}1)\big) + T - \langle T\rangle$$

- $T_\text{clim}$: the climatological transport, the seasonal column change minus the seasonal coupled flux. It
  balances each cell's mean flux (without it a column integrates its local mean flux: thousands of stds a year).
- $L$: the UNet's change for the column, in units of the column's seasonal std (the transport anomaly).

So the ocean total of each column changes by exactly what the coupler's flux put in, every day, and with $L = 0$
the column anomaly changes only by the flux anomaly.

**Persistence start**: the UNet's last layer starts at zero, so the untrained model predicts "tomorrow's anomaly =
today's" for the surface, and the columns' anomalies change by the flux anomaly only. A randomly initialised network instead grows the state's
z-scores to thousands within a month of daily steps, past what the bulk formulae can take.
""")
code(crps_cell(16))
code(crps_cell(17))
code(verbatim("src/Experiment/constraints.py", ["GridScaleDissipation"]))
code(verbatim("src/Experiment/daily.py", ["FluxFormStep", "MEMORY_BLOCK_DAYS", "MEMORY_DAYS", "network_prior", "advance_history",
                                          "daily_coupled_rollout", "daily_training_rollout"]))
code(r'''
# Input channels: (2 block means + 2 days) x 6 state variables + 4 forcings = 28. The widths follow the monthly
# network's 16 physical inputs (2 states + 4 forcings), so the UNet is the same size.
n_inputs = (2 + N_PRIOR) * len(PROGNOSTIC) + len(FORCING)
n_width = N_PRIOR * len(PROGNOSTIC) + len(FORCING)

L.seed_everything(SEED)
unet = UNet(input_channel_count=n_inputs, output_channel_count=len(PROGNOSTIC), width_multiplier=WIDTH_MULTIPLIER,
            width_channel_count=n_width)
# Persistence start: the output layer's weights and bias at zero, so the network's change is 0 everywhere.
with torch.no_grad():
    unet.dec3.conv.weight.zero_()
    unet.dec3.conv.bias.zero_()
model = ForwardEmulator(unet, n_prognostic=len(PROGNOSTIC)).to(memory_format=torch.channels_last)
model.tendency_network.compile()
step = FluxFormStep(model, fields, coupler.forcing_mean[:, :2].cpu(), column_channels=COLUMN_CHANNELS).to(DEVICE)
dissipation = GridScaleDissipation(mask, DISSIPATION).to(DEVICE)
print(f"UNet parameters: {sum(p.numel() for p in model.parameters()):,}")


def true_prior(first_days):
    """
    ACCESS-OM2's states (z-scores) before each first day, oldest first:
        prior   (B, 2 x 6, H, W) the two days before it
        history (B, MEMORY_DAYS, 6, cells) the MEMORY_DAYS days before those, at the ocean cells
    """
    first_days = torch.as_tensor(first_days).cpu()
    days = first_days[:, None] + torch.arange(-N_PRIOR - MEMORY_DAYS, 0)                    # (B, 62)
    z = state_z[days.flatten()].to(DEVICE).float().reshape(len(first_days), N_PRIOR + MEMORY_DAYS, len(PROGNOSTIC), -1)
    prior = coupler.to_grid(z[:, MEMORY_DAYS:].flatten(1, 2))
    return prior, z[:, :MEMORY_DAYS].contiguous()


# Checks on one day (15 June 2010), from ACCESS-OM2's days before.
day = torch.tensor([day_index["2010-06-15"]], device=DEVICE)
prior, history = true_prior(day)
with torch.no_grad():
    _, flux_previous = coupler(prior[:, :len(PROGNOSTIC)], day - 1)
    forcing, flux_next = coupler(prior[:, len(PROGNOSTIC):], day)
    pred = step(network_prior(prior, history, coupler.to_grid), forcing, coupler.mask, day, flux_previous[:, :2], flux_next[:, :2])
latest = prior[:, len(PROGNOSTIC):]
print("persistence start: largest |change| of the surface z-scores:",
      f"{(pred[:, SURFACE_CHANNELS] - latest[:, SURFACE_CHANNELS]).abs().max().item():.2e}")
before = (step.column_physical(step.at_ocean(latest[:, COLUMN_CHANNELS]), day - 1) * coupler.cell_area).sum(-1)
after = (step.column_physical(step.at_ocean(pred[:, COLUMN_CHANNELS]), day) * coupler.cell_area).sum(-1)
put_in = (DAY_SECONDS * 0.5 * (flux_previous[:, :2] + flux_next[:, :2]).double() * coupler.cell_area).sum(-1)
print("flux form: (change of the ocean totals) / (what the flux put in) - 1 =", [f"{x:.1e}" for x in ((after - before) / put_in - 1)[0].tolist()])
''')

# =====================================================================================================================
md(r"""
## 6. Loss functions

As the monthly notebooks: area-weighted **MSE** (stage 1) or fair **CRPS** (stage 2), each plus 2 × the
**spectral** loss (log energy per zonal wavenumber band), all in z-scores.

- **Surface** (SST, SSS, u, v): every scored day, against ACCESS-OM2's day.
- **Columns** (OHC, freshwater content): every whole calendar month inside the scored days, the monthly mean of the
  predicted days against ACCESS-OM2's monthly mean, both as z-scores of that month (the month's mean of the daily
  climatology and std). Weight `COLUMN_WEIGHT`.
""")
code(crps_cell(20))
code(r'''
def mse(pred_t, target_t, mask, area, n_members):
    return field_loss(pred_t=pred_t, target_t=target_t, mask=mask, area=area, method="mse")


def crps(pred_t, target_t, mask, area, n_members):
    return field_loss(pred_t=pred_t, target_t=target_t, mask=mask, area=area, n_members=n_members, method="crps")


with xr.open_dataset(GRID_PATH) as grid:
    row_length_km = grid_row_length_km(grid["geolat_t"].values, grid["geolon_t"].values)
spectral = spectral_loss(row_length_km=row_length_km, n_lon=W)

STAGE1_LOSSES = {"mse": (1.0, mse), "spectral": (SPECTRAL_WEIGHT, spectral)}
STAGE2_LOSSES = {"crps": (1.0, crps), "spectral": (SPECTRAL_WEIGHT, spectral)}

# The columns' monthly climatology and std: the month's mean of the daily seasonal ones (months, 2, cells).
column_mean_daily = fields["state_mean"][:, COLUMN_CHANNELS].double()
column_std_daily = fields["state_std"][:, COLUMN_CHANNELS].double()
doy = fields["day_of_year"]
month_column_mean = torch.zeros(len(months), 2, len(ocean_index), dtype=torch.float64)
month_column_std = torch.zeros_like(month_column_mean)
month_column_mean.index_add_(0, day_month, column_mean_daily[doy])
month_column_std.index_add_(0, day_month, column_std_daily[doy])
month_column_mean /= month_length[:, None, None]
month_column_std /= month_length[:, None, None]
''')

# =====================================================================================================================
md(r"""
## 7. Rollout training

A sample is a month of the training period. Each batch, for each sample:

1. pick its first scored day: the month's 1st for a `MONTH_DAYS` rollout, otherwise a random day of the month;
2. start `free days` before it from ACCESS-OM2's two days before that;
3. run the free days on the model's own predictions without gradients (pushforward), then the scored days with
   them, each day's forcing from the coupler on the model's own previous day;
4. score the surface every scored day, and the columns' monthly mean of every whole month in them.

Each scored day is recomputed in the backward pass instead of kept (a month of daily UNets would not fit). Each GPU
takes an equal share of the samples; in stage 2 each sample is rolled out `TRAIN_MEMBERS` times side by side.
""")
code(crps_cell(23))
code(r'''
class DailyRolloutTraining(L.LightningModule):

    def __init__(self, step, losses, schedule, lr, epochs, members, input_noise):
        super().__init__()
        self.step = step               # FluxFormStep around the network being trained
        self.losses = losses
        self.schedule = schedule       # {first epoch: (free days, scored days)}
        self.lr, self.epochs = lr, epochs
        self.members = members         # rollouts per sample: 1 = deterministic, TRAIN_MEMBERS = CRPS ensemble
        self.input_noise = input_noise
        # Small per-month tables, on the GPU with the module. The daily data stays memory-mapped on the host.
        self.register_buffer("month_first_day", month_first_day.clone(), persistent=False)
        self.register_buffer("month_length", month_length.clone(), persistent=False)
        self.register_buffer("month_column_mean", month_column_mean.float(), persistent=False)
        self.register_buffer("month_column_std", month_column_std.float(), persistent=False)
        self.register_buffer("column_monthly", fields["column_monthly"].float().clone(), persistent=False)
        self.register_buffer("mask", mask.clone(), persistent=False)
        self.register_buffer("area", area.float().clone(), persistent=False)

    def rollout_loss(self, sample_months, n_free, n_scored, input_noise):
        # First scored day of every sample: the 1st of its month for a whole-month rollout, else a random day of it.
        first = self.month_first_day[sample_months]
        if n_scored < 28:
            first = first + (torch.rand(len(sample_months), device=first.device) * self.month_length[sample_months]).long()
        first = first.repeat_interleave(self.members)               # members of a sample side by side
        first_days = first - n_free

        prior, history = true_prior(first_days)
        predictions, monthly, slot_months, whole = daily_training_rollout(
            self.step, coupler, prior, history, first_days, n_free, n_scored, input_noise)

        loss_parts = {name: 0.0 for name in self.losses}
        # Surface, every scored day, against ACCESS-OM2's day.
        for k in range(n_scored):
            truth = coupler.to_grid(state_z[(first + k).cpu()].to(self.device).float())
            for name, (weight, loss_function) in self.losses.items():
                loss_parts[name] = loss_parts[name] + weight * loss_function(
                    pred_t=predictions[:, k, SURFACE_CHANNELS], target_t=truth[:, SURFACE_CHANNELS],
                    mask=self.mask, area=self.area, n_members=self.members) / n_scored
        # Columns, every whole month, monthly means as that month's z-scores. Members of a sample share their days,
        # so a slot is whole for all of them or none.
        whole_slots = [s for s in range(whole.shape[1]) if whole[:, s].any()]
        for s in whole_slots:
            rows = whole[:, s].nonzero().squeeze(1)
            m = slot_months[rows, s]
            mean, std = self.month_column_mean[m], self.month_column_std[m]
            pred_z = coupler.to_grid(((monthly[rows, s] - mean) / std).float())
            true_z = coupler.to_grid((self.column_monthly[m] - mean) / std)
            for name, (weight, loss_function) in self.losses.items():
                loss_parts[name] = loss_parts[name] + COLUMN_WEIGHT * weight * loss_function(
                    pred_t=pred_z, target_t=true_z, mask=self.mask, area=self.area, n_members=self.members) / len(whole_slots)
        return sum(loss_parts.values()), {name: value.detach() for name, value in loss_parts.items()}

    def training_step(self, sample_months):
        latest_start = max(first_epoch for first_epoch in self.schedule if first_epoch <= self.current_epoch)
        n_free, n_scored = self.schedule[latest_start]
        loss, loss_parts = self.rollout_loss(sample_months, n_free, n_scored, self.input_noise)
        # Stop on a non-finite loss (under mixed precision it would silently skip the update), on every GPU at once:
        # a copy that stopped alone left the others waiting for it at the next gradient exchange until the job's end.
        non_finite = (~torch.isfinite(loss.detach())).float()
        if WORLD_SIZE > 1:
            torch.distributed.all_reduce(non_finite)
        if non_finite > 0:
            raise FloatingPointError(f"Non-finite training loss in epoch {self.current_epoch} on {int(non_finite)} GPU(s)")
        self.log("train_loss", loss, prog_bar=True, on_step=False, on_epoch=True, batch_size=len(sample_months), sync_dist=True)
        self.log_dict({f"train_{name}": value for name, value in loss_parts.items()},
                      on_step=False, on_epoch=True, batch_size=len(sample_months), sync_dist=True)
        return loss

    def validation_step(self, sample_months):
        loss, loss_parts = self.rollout_loss(sample_months, *VALID_SCHEDULE, 0.0)
        self.log("val_loss", loss, prog_bar=True, on_step=False, on_epoch=True, batch_size=len(sample_months), sync_dist=True)
        self.log_dict({f"val_{name}": value for name, value in loss_parts.items()},
                      on_step=False, on_epoch=True, batch_size=len(sample_months), sync_dist=True)

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.step.parameters(), lr=self.lr)
        return {"optimizer": optimizer, "lr_scheduler": torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs)}


train_months = torch.arange(month_index[TRAIN[0]], month_index[TRAIN[1]] + 1)
valid_months = torch.arange(month_index[VALID[0]], month_index[VALID[1]] + 1)


def train_stage(training, stage_dir, epochs, batch, draws):
    # Every training month `draws` times per epoch. drop_last: every training batch the same size (a smaller last one
    # would make torch.compile recompile).
    train_loader = DataLoader(train_months.repeat(draws), batch_size=batch // WORLD_SIZE, shuffle=True, drop_last=True)
    valid_loader = DataLoader(valid_months, batch_size=batch // WORLD_SIZE)
    trainer = L.Trainer(
        max_epochs=epochs,
        accelerator="gpu",
        devices=WORLD_SIZE // N_NODES,
        num_nodes=N_NODES,
        # broadcast_buffers=False: the module's buffers (climatologies, ~1 GB) are the same on every GPU.
        strategy=SlurmDDP(broadcast_buffers=False) if WORLD_SIZE > 1 else "auto",
        precision="16-mixed",
        benchmark=True,
        num_sanity_val_steps=0,
        enable_model_summary=False,
        logger=CSVLogger(save_dir=str(stage_dir), name="", version=""),
        callbacks=[ModelCheckpoint(dirpath=stage_dir / "checkpoints", save_last=True, enable_version_counter=False)],
    )
    trainer.fit(training, train_loader, valid_loader, ckpt_path=prepare_resume(stage_dir))
''')

# =====================================================================================================================
md("## 8. Train")
code(r'''
# ======================= Stage 1: deterministic (MSE + 2 x spectral), 1 -> 5 -> 15 days -> a month -> a month after a free year =======================
stage1_dir = RUN_DIR / "deterministic"
stage1_weights = stage1_dir / "weights.pt"
if stage1_weights.exists():
    model.load_state_dict(torch.load(stage1_weights, map_location="cpu"))
    print(f"Stage 1: loaded trained weights from {stage1_weights}")
else:
    L.seed_everything(SEED + RANK)
    training = DailyRolloutTraining(step, STAGE1_LOSSES, STAGE1_SCHEDULE, STAGE1_LR, STAGE1_EPOCHS, members=1, input_noise=0.0)
    train_stage(training, stage1_dir, STAGE1_EPOCHS, STAGE1_BATCH, STAGE1_DRAWS)
    if RANK == 0:
        torch.save(model.state_dict(), stage1_weights)
    print(f"Stage 1: trained, saved {stage1_weights}")
    del training
    torch.cuda.empty_cache()
step.to(DEVICE)   # Lightning hands a trained module back on the CPU
''')
code(r'''
# The stage 2 network: the same UNet with NOISE_CHANNELS more inputs, started from stage 1 (noise weights at zero).
L.seed_everything(SEED)
ensemble_unet = UNet(input_channel_count=n_inputs + NOISE_CHANNELS, output_channel_count=len(PROGNOSTIC),
                     width_multiplier=WIDTH_MULTIPLIER, width_channel_count=n_width)
ensemble_model = ForwardEmulator(ensemble_unet, n_prognostic=len(PROGNOSTIC), noise_channels=NOISE_CHANNELS)
ensemble_model = load_trunk(ensemble_model, model.state_dict()).to(memory_format=torch.channels_last)
ensemble_model.tendency_network.compile()
ensemble_step = FluxFormStep(ensemble_model, fields, coupler.forcing_mean[:, :2].cpu(), column_channels=COLUMN_CHANNELS).to(DEVICE)
''')
code(r'''
# ======================= Stage 2: CRPS ensemble (CRPS + 2 x spectral), 4 members, a month after 0, 365, 1460 free days =======================
stage2_dir = RUN_DIR / "crps_ensemble"
stage2_weights = stage2_dir / "weights.pt"
if stage2_weights.exists():
    ensemble_model.load_state_dict(torch.load(stage2_weights, map_location="cpu"))
    print(f"Stage 2: loaded trained weights from {stage2_weights}")
else:
    L.seed_everything(SEED + RANK)
    training = DailyRolloutTraining(ensemble_step, STAGE2_LOSSES, STAGE2_SCHEDULE, STAGE2_LR, STAGE2_EPOCHS,
                                    members=TRAIN_MEMBERS, input_noise=STAGE2_INPUT_NOISE)
    train_stage(training, stage2_dir, STAGE2_EPOCHS, STAGE2_BATCH, STAGE2_DRAWS)
    if RANK == 0:
        torch.save(ensemble_model.state_dict(), stage2_weights)
    print(f"Stage 2: trained, saved {stage2_weights}")
    del training
    torch.cuda.empty_cache()
ensemble_step.to(DEVICE)

# The other copies of the notebook were there only to train: the tests run once, in copy 0.
if RANK > 0:
    os._exit(0)
''')
code(r'''
# Training curves. Validation always scores a month from the true state, so its loss is comparable across epochs.
fig, axes = plt.subplots(1, 2, figsize=(13, 4), constrained_layout=True)
for ax, stage_folder in zip(axes, ["deterministic", "crps_ensemble"]):
    metrics = read_metrics(RUN_DIR / stage_folder)
    for column in ["train_loss", "val_loss"]:
        rows = metrics.dropna(subset=[column])
        ax.plot(rows["epoch"], rows[column], label=column, lw=2)
    ax.set_title(stage_folder)
    ax.set_xlabel("epoch")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
fig.savefig(FIG_DIR / "training_curves.png", dpi=150, bbox_inches="tight")
''')

# =====================================================================================================================
md(r"""
## 9. Skill test: 2005–2018, coupled

From ACCESS-OM2's states of 30–31 January 2005, every day to 31 December 2018 on the model's own predictions, the
fluxes from the coupler on its own surface: the deterministic network (1 member) and the ensemble
(`EVAL_MEMBERS`). Scored as monthly means (the columns have no daily truth), as anomalies from the monthly mean of
the daily climatology:

- **RMSE** of the (ensemble-mean) monthly anomaly, area-weighted, against **climatology** (the RMS of ACCESS-OM2's
  anomaly) and **persistence** (January 2005's anomaly held).
- **Spread**: RMS std across members (≈ RMSE of the ensemble mean for a reliable ensemble).
- **Budget**: the change of the ocean-total columns against the coupled fluxes (closed by construction).
""")
code(r'''
weight_cells = (coupler.cell_area / coupler.cell_area.sum()).cpu()
state_mean_daily = fields["state_mean"]
state_std_daily = fields["state_std"]


def true_monthly(month_list):
    """ACCESS-OM2's monthly means (months, 6, cells), physical units, and the monthly mean of the daily climatology:
    the columns from the monthly data, the surface averaged over its days."""
    truth, clim = [], []
    for m in month_list.tolist():
        days = torch.arange(int(month_first_day[m]), int(month_first_day[m] + month_length[m]))
        entry = doy[days]
        physical = state_z[days].double() * state_std_daily[entry].double() + state_mean_daily[entry].double()
        x = physical.mean(0)
        x[COLUMN_CHANNELS] = fields["column_monthly"][m].double()
        truth.append(x.float())
        clim.append(state_mean_daily[entry].double().mean(0).float())
    return torch.stack(truth), torch.stack(clim)


def area_rms(x):
    """Area-weighted RMS over the ocean cells of (..., cells) -> (...)."""
    return (x.double() ** 2 * weight_cells).sum(-1).sqrt()


first, last = day_index[TEST_START], day_index[TEST_END]
tests = {}
for name, test_step, members in (("deterministic", step, 1), ("ensemble", ensemble_step, EVAL_MEMBERS)):
    torch.manual_seed(SEED)
    started = pd.Timestamp.now()
    prior, history = true_prior([first])
    tests[name] = daily_coupled_rollout(test_step, coupler, prior, history, first, last - first + 1, dissipation, members=members)
    print(f"{name}: {last - first + 1} days x {members} member(s) in {(pd.Timestamp.now() - started).total_seconds() / 60:.1f} min")

test_months = tests["ensemble"]["months"]
truth, clim = true_monthly(test_months)                         # (months, 6, cells)
true_anomaly = truth - clim
persistence = true_monthly(test_months[:1] - 1)
persistence_anomaly = (persistence[0] - persistence[1])[0]     # January 2005, (6, cells)
test_dates = pd.to_datetime([months[m] for m in test_months.tolist()])
''')
code(r'''
units = ["J/m2", "kg/m2", "K", "psu", "m/s", "m/s"]
fig, axes = plt.subplots(3, 2, figsize=(13, 10), sharex=True, constrained_layout=True)
for v, ax in enumerate(axes.flat):
    for name, colour in (("deterministic", "tab:blue"), ("ensemble", "tab:orange")):
        anomaly = tests[name]["monthly"][:, :, v] - clim[None, :, v]          # (members, months, cells)
        ax.plot(test_dates, area_rms(anomaly.mean(0) - true_anomaly[:, v]), color=colour, lw=1.5, label=f"{name} RMSE")
        if name == "ensemble":
            ax.plot(test_dates, area_rms(anomaly.std(0)), color=colour, lw=1, ls="--", label="ensemble spread")
    ax.plot(test_dates, area_rms(true_anomaly[:, v]), color="k", lw=1, label="climatology")
    ax.plot(test_dates, area_rms(persistence_anomaly[None, v] - true_anomaly[:, v]), color="grey", lw=1, ls=":", label="persistence")
    ax.set_title(f"{PROGNOSTIC[v]} ({units[v]})")
    ax.grid(alpha=0.3)
axes[0, 0].legend(frameon=False, fontsize=8)
fig.savefig(FIG_DIR / "skill_test_rmse.png", dpi=150, bbox_inches="tight")

# Ocean-total budget of the columns: day-to-day change against the coupled fluxes (trapezoid over the two days).
for name in tests:
    totals, flux = tests[name]["column_totals"], tests[name]["flux_totals"][..., :2]
    change = totals[:, 1:] - totals[:, :-1]
    put_in = DAY_SECONDS * 0.5 * (flux[:, 1:] + flux[:, :-1])
    print(f"{name}: ocean-total budget residual / daily flux, rms: heat {((change - put_in)[..., 0].pow(2).mean().sqrt() / put_in[..., 0].pow(2).mean().sqrt()):.1e}, "
          f"freshwater {((change - put_in)[..., 1].pow(2).mean().sqrt() / put_in[..., 1].pow(2).mean().sqrt()):.1e}")
''')
code(r'''
# Global-mean monthly anomalies, model against ACCESS-OM2.
fig, axes = plt.subplots(3, 2, figsize=(13, 10), sharex=True, constrained_layout=True)
for v, ax in enumerate(axes.flat):
    ax.plot(test_dates, (true_anomaly[:, v].double() * weight_cells).sum(-1), color="k", lw=2, label="ACCESS-OM2")
    for name, colour in (("deterministic", "tab:blue"), ("ensemble", "tab:orange")):
        anomaly = tests[name]["monthly"][:, :, v] - clim[None, :, v]
        for member in range(anomaly.shape[0]):
            ax.plot(test_dates, (anomaly[member].double() * weight_cells).sum(-1), color=colour, lw=0.8, alpha=0.6,
                    label=name if member == 0 else None)
    ax.set_title(f"global mean {PROGNOSTIC[v]} anomaly ({units[v]})")
    ax.grid(alpha=0.3)
axes[0, 0].legend(frameon=False, fontsize=8)
fig.savefig(FIG_DIR / "skill_test_global_means.png", dpi=150, bbox_inches="tight")
''')

# =====================================================================================================================
md(r"""
## 10. Stability: 20-year coupled control

The atmosphere and sea ice of 1 May 1990 – 30 April 1991 repeated `CONTROL_YEARS` times, coupled, from
ACCESS-OM2's states of 29–30 April 1990 (one member each network). Each year carries on from the last two days and
the last day's fluxes of the year before. Annual global-mean anomalies against ACCESS-OM2's 1970–2018 range of
annual global means, and the largest |z| over the ocean at the end of every year.
""")
code(r'''
first, last = day_index[CONTROL_YEAR[0]], day_index[CONTROL_YEAR[1]]
all_truth, all_clim = true_monthly(torch.arange(len(months)))
true_annual = (all_truth - all_clim).double().reshape(len(months) // 12, 12, len(PROGNOSTIC), -1).mean(1)
true_annual_global = (true_annual * weight_cells.double()).sum(-1)                  # (years, 6)

controls = {}
for name, control_step in (("deterministic", step), ("ensemble", ensemble_step)):
    torch.manual_seed(SEED)
    (prior, history), flux_previous = true_prior([first]), None
    annual, largest = [], []
    for year in range(CONTROL_YEARS):
        run = daily_coupled_rollout(control_step, coupler, prior, history, first, last - first + 1, dissipation, members=1,
                                    flux_previous=flux_previous)
        prior, history, flux_previous = run["last_state"], run["last_history"], run["last_fluxes"]
        _, run_clim = true_monthly(run["months"])
        annual.append(((run["monthly"][0] - run_clim).double().mean(0) * weight_cells).sum(-1))
        largest.append(step.at_ocean(prior[:, -len(PROGNOSTIC):]).abs().amax(dim=(0, 2)).cpu())
    controls[name] = {"annual": torch.stack(annual), "largest": torch.stack(largest)}
    print(f"{name}: largest |z| in year {CONTROL_YEARS}:", dict(zip(PROGNOSTIC, [round(x, 1) for x in controls[name]["largest"][-1].tolist()])))

fig, axes = plt.subplots(3, 2, figsize=(13, 10), sharex=True, constrained_layout=True)
years = np.arange(1, CONTROL_YEARS + 1)
for v, ax in enumerate(axes.flat):
    ax.axhspan(float(true_annual_global[:, v].min()), float(true_annual_global[:, v].max()), color="grey", alpha=0.25,
               label="ACCESS-OM2 1970-2018 range")
    for name, colour in (("deterministic", "tab:blue"), ("ensemble", "tab:orange")):
        ax.plot(years, controls[name]["annual"][:, v], color=colour, lw=2, label=name)
    ax.set_title(f"annual global mean {PROGNOSTIC[v]} anomaly ({units[v]})")
    ax.grid(alpha=0.3)
axes[-1, 0].set_xlabel("control year")
axes[-1, 1].set_xlabel("control year")
axes[0, 0].legend(frameon=False, fontsize=8)
fig.savefig(FIG_DIR / "control_global_means.png", dpi=150, bbox_inches="tight")
''')

md(r"""
## Notes

- New notebook (December 2026), from the design of `Ocean_Emulator_UNet_CRPS.ipynb`: same UNet, losses and
  coupler physics, with a daily step, flux-form columns and a persistence start.
- Not yet here: the CRPS noise scaled by ACCESS-OM2's intrinsic variability maps, and the 49-year variability
  benchmark (`research/variability.py` for the monthly emulators).
""")

# =====================================================================================================================
nb = {"cells": [], "metadata": json.load(open(REPO / "notebooks" / "Ocean_Emulator_UNet_CRPS.ipynb"))["metadata"],
      "nbformat": 4, "nbformat_minor": 5}
for k, (kind, text) in enumerate(cells):
    lines = text.splitlines(keepends=True)
    cell = {"cell_type": kind, "id": f"daily-{k:02d}", "metadata": {}, "source": lines}
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    nb["cells"].append(cell)
out = REPO / "notebooks" / "Ocean_Emulator_Daily.ipynb"
json.dump(nb, open(out, "w"), indent=1)
open(out, "a").write("\n")
print(f"wrote {out}: {len(cells)} cells")
