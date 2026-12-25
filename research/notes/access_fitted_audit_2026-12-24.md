# Which parts of the v18f step are tied to ACCESS-OM2, and physical replacements (2026-12-24)

User aim (2026-12-24): 1000-year stability, not zero drift; no caps fitted to ACCESS; the model must stand on its own
out of regime (warming/cooling climates, ensembles, millennial runs). ACCESS checks stay useful only as "this limit does
not act on realistic states".

Code: research/joint_v18f/fast.py (line numbers as of this date).

## A. Physical already (keep)

| Piece | Where | Basis |
|---|---|---|
| CFL speed limit, ocean and ice | `cfl_speed` (l.114), forward, `ice_drag` | grid spacing and step length only |
| Conservation: flux-form transports, limiter keeps column means within neighbours' range | `_ocean` ~l.690 | monotone scheme |
| Positivity (salt >= 0), freezing point, frazil | `_ocean` | thermodynamics |
| MOM5 horizontal friction, bottom drag (Cd, U_RESIDUAL) | `hfric`, `drag_over_depth` | ACCESS-OM2's *namelist* values: model physics, not fitted to output |
| CICE ice-ocean drag on ocean and ice | `_ocean` l.~630, `ice_drag` | CICE's drag law and constants |
| Conduction bound on basal growth | `_ice` | CICE thermodynamics (k_ice, k_snow, L, rho_i) |
| Ridging can't create volume or area (v18c/d) | `_ice` | conservation |
| Thin-category zap (H_ZAP 1 cm), cell zap (AREA_ZAP) | `_ice` | CICE's zap_small_areas (puny thresholds) |
| Surface heat budget of the ice | `surface.budget` | CICE |
| SSS restoring | `nat.restoring_salt_flux` | part of ACCESS-OM2's forced (OMIP) configuration; keep for forced runs, flag for coupled/out-of-regime use |
| Sea level within +-0.5 ht | `_core` | wetting/drying limit of the grid |

## B. Tied to ACCESS output (replace)

Ordered by how strongly they pin the model to ACCESS's climate.

1. **`prescribed` climatological tendency** (l.~676). Each step adds ACCESS's climatological change of column heat and salt
   (minus its mean surface flux), whatever the state. Out of regime it imposes ACCESS's seasonal cycle of column content.
   *Replacement:* the network predicts the whole column tendency (as NET_TOTAL weights did), or the prescribed part is made
   state-free and zero-mean over the year (seasonal cycle only), with its amplitude learned. Needs retraining; biggest change.
2. **`s_pull`: SSS nudged towards ACCESS's daily climatology** (l.~619, `surface_mixing_v7.pt` "pull"). A direct relaxation
   to ACCESS's SSS. *Replacement:* remove; MOM's own restoring (A, above) is the model's real one.
3. **`rest`: replayed residual of the coupler's fluxes** (inputs["rest"]). The part of ACCESS's surface fluxes the
   emulator doesn't compute, replayed per day. Out of regime it is ACCESS's fluxes. *Replacement:* compute the missing terms
   (find out what dominates: runoff heat, ice-ocean heat, nonpme), else keep as forcing for forced runs only.
4. **Normalisation by ACCESS's daily climatology** (`normalisation*.pt`: per-cell, per-day mean and std). The network sees
   anomalies from ACCESS's climatology; a 3 C warmer ocean is a large z everywhere, far outside training.
   *Replacement:* fixed global (or per-variable, per-depth-class) scaling with no seasonal or per-cell mean; or train with
   shifted-climate augmentation. Architectural.
5. **Column mixing rates and monthly gaps** (`colmix.pt`: col_rate, col_gap, fitted on ACCESS 1970-2003). Surface relaxes
   to column mean + ACCESS's usual gap. *Replacement:* vertical exchange from physics: background diffusivity (MOM's
   namelist kappa) over the column depth, plus convection (C.1); gap free to evolve.
6. **`salt_rate` effective mixing depth** (`surface_mixing_v7.pt` "rate"). Fitted depth over which surface salt fluxes act.
   *Replacement:* MOM's top-cell thickness (dzt0 (1 + eta/ht)), as SST uses.
7. **SST/SSS envelope SST <= T_col + 30, SSS <= S_col + 10** (l.799). Constants from ACCESS's ranges.
   *Replacement:* remove SSS_ABOVE once convection holds (a salty surface is unstable and mixes); SST_ABOVE: a warm surface
   is stable, no physical cap; keep only as a non-finite guard far outside physics (e.g. SST < 45 C).
8. **CONV_DEADZONE 1 psu** (chosen from ACCESS frequency). *Replacement:* see C.1.
9. **ICE_GROW_HEADROOM x3** (chosen from ACCESS clipping). *Replacement:* add CICE's snow-ice (flooding) term and the
   ocean heat flux, then headroom 1 (pure conduction + flooding + frazil).
10. **ICE_H_MAX 15 m** (arbitrary strength stand-in). *Replacement:* CICE's ice strength P = P* h exp(-C (1 - a)),
    P* = 2.75e4 N/m2, C = 20 (CICE constants), limiting convergence where the compressive work exceeds P.
11. **CANCEL 0.25** (share of the budget's melt the network may cancel) and **ICE_LAYER 100 m** (tuned on skill).
    *Replacement:* CANCEL 0 with the network correcting only the bottom/lateral melt; ICE_LAYER = the top cell or the
    mixed layer.
12. Training-side only: `OOR_RATE` (ACCESS deep decay rates in the out-of-range loss), `cell_range_v7` (free-run
    diagnostics). Fine as diagnostics; the loss target could use the physical relaxation rate instead.

## C. Physical forms for the newer limits

1. **Convection without a tuned dead zone.** The column mean is a proxy for the water below the mixed layer; the excess
   test against it is physical, the 1 psu dead zone is not. Use dead zone 0 with a smooth rate (CONV_RATE x excess):
   ACCESS check with dead zone 0 acted in 3.5-7.4% of cells, mostly high-latitude shelves and Southern Ocean winter:
   where convection happens. Small changes there (median 0.001-0.004 psu/day). Accept.
2. **Ice growth:** conduction + snow-ice + frazil, headroom 1.
3. **Ice convergence:** CICE strength (B.10).

## Order of work
- Now (no retrain needed to test): long free runs (Spartan, repeat-decade forcing) of the best weights, logging which
  limits bind and how often; that tells which caps the network leans on.
- v19 (one retrain): B.2, B.6, B.7 (SSS part), C.1, C.2, C.3 (B.10), B.11. Small, physical, local.
- v20 (architectural): B.1, B.4, B.3: needs design and the user's view.
