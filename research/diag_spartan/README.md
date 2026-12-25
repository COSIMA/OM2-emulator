# Spartan diagnostics for the v20 free runs (25 Dec 2026)

Paths come from the environment: `OM2_ROOT` (the grid in rerun_step/), `OM2_RESEARCH` (vbound/tmask.npy), `DIAG_DIR`
(the ACCESS-OM2 series truth_series_1980s.npz / truth_series_2005_2010.npz), `MONTHLY_DIR` (the fuller log's monthly means).

## Scripts
- `guard_test.py WEIGHTS LABEL`: one-day windows from ACCESS-OM2's states (fast.window, 2 members, uncompiled), 8 starts in
  1990. Prints the day-1 ocean loss, each ocean variable's RMS error (member mean, the loss's z) and the share of cells each
  guard changes per step. Needs a fast.py with the guard switches (patches/guard_switches_v20h_fast.diff: GUARD_A reset,
  GUARD_B Courant cap, GUARD_D virtual heat, GUARD_STATS counts). With LAYER_IN_COLUMN / SST_SOURCE / CONV_RATE from the env.
  Run from the code directory. It found v20h's mouth reset (SST error 4.95 -> 0.26), then LAYER_IN_COLUMN and convection.
- `ant_report.py LOG...`: side-by-side Antarctic table (Aug-Oct growth per unit area and area, Dec area and thickness,
  Feb remnant, year-10 volumes, SSS and column-T drift per decade, max SST) against ACCESS-OM2's 1980s.
- `swap_compare.py LOG...`: forcing-swap test (2005-2010) means and trends per decade against ACCESS-OM2.
- `plot_swap.py LOG OUT.png TITLE`: the same as six panels.
- `eta_where.py RUN`: global-mean eta from the monthly means, split by latitude band, with the cells at the eta cap.
- `sss_where2.py RUN`: annual SSS change split by latitude band, iced vs ice-free, shallow.

## Log hooks (patches/)
- `fuller_log_v20m_fast.diff`, `fuller_log_HOT_ETA_v20m_full.diff`: the fuller daily log (GROW / BUD / CIRC / ICE / OCN /
  WARN lines, monthly SST/SSS/aice/eta means) plus HOT (3 hottest cells with column T/S, ice, depth, position) and ETA (min,
  max, cells < -2 m, cells at the cap). The fast.py part fails 3 hunks on v20 code (SST-region counters); harmless.
- `sbud_sflux_v20m_fast.diff`, `sbud_sflux_v20m_full.diff`: uncompiled copy (self.core = self._core), 120 days. SFLUX line:
  the area-mean SSS change from the salt flux and the dilution. SBUD line: per stage of the layer update (network, reset,
  fluxes, convection, clamp, LAYER_IN_COLUMN, SSS_ABOVE).
