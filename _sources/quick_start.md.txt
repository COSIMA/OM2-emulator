# Quick start

You run ACCESS-OEm from Jupyter notebooks, which call a Python package (`src/`) with its own test suite. Each notebook
is a complete experiment, from data to results: it loads the ACCESS-OM2 data, sets up the coupler (which computes the
surface fluxes) and the network, trains the emulator, and evaluates it against ACCESS-OM2 in free runs.

## 1. Get the code

```bash
git clone git@github.com:COSIMA/OM2-emulator.git
cd OM2-emulator
git checkout setonix
```

## 2. Pick an emulator

| Notebook | Step | Network | What it is for |
|---|---|---|---|
| `Ocean_Emulator_UNet.ipynb` | month | deterministic UNet | the reference monthly emulator |
| `Ocean_Emulator_UNet_CRPS.ipynb` | month | UNet + noise, CRPS ensemble | monthly ensembles |
| `Ocean_Emulator_Daily.ipynb` | day | deterministic, then CRPS ensemble | the daily emulator: smaller coupling lag |

Every setting is in the notebook's **Settings** cell (section 2): data paths, dates, rollout schedules, epochs,
learning rates, batch sizes, ensemble size, seed.

## 3. Run it

Interactively, open the notebook with the project's kernel and run all cells. A notebook loads weights that already
exist in its run folder and trains only the stages that have none, so re-running it after training goes straight to
the tests.

As a batch job (training takes hours), submit from the root of your clone; see [running on HPC](running_on_hpc.md):

```bash
# Setonix: one node, 8 MI250X GCDs, data parallel
sbatch --export=ALL,NOTEBOOK=Ocean_Emulator_Daily,SEED=42 jobs/run_notebook.slurm

# Gadi: one GPU
qsub -v NOTEBOOK=Ocean_Emulator_UNet_CRPS,NOTEBOOK_COMMIT=$(git rev-parse HEAD) jobs/run_notebook.pbs
```

The job takes the notebook from git at `NOTEBOOK_COMMIT`, so commit any change to its Settings before submitting.
The data paths need no change: the notebooks pick Gadi's or Setonix's.

The executed notebook, with every output and figure, is written to `runs/`; trained weights to the notebook's
`RUN_DIR` (one folder per training stage) and figures to its `FIG_DIR`.

## 4. Read the results

Each notebook ends with the same two tests:

- **Skill test, 2005–2018, coupled**: from ACCESS-OM2's state in early 2005 the emulator runs freely to December
  2018 under the real atmosphere and sea ice, with its own coupled fluxes. Scored against ACCESS-OM2, persistence
  and climatology.
- **Stability control, 20 years**: the 1990–91 repeat-year forcing of ACCESS-OM2's RYF runs, repeated. There is no
  truth; the state must stay within the range ACCESS-OM2 visits.

See [validation](validation.md) for what the current emulators achieve.
