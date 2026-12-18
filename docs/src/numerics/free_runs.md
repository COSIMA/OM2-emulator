# Free runs

A free run starts from ACCESS-OM2's state and steps on its own predictions for years, every step coupled. Two
things keep it bounded beyond what training gives.

## Grid-scale dissipation

The network passes noise at the scale of the grid on almost unchanged (one-step gain 0.97–1.00 for white noise).
Coupled, that noise grew until the control left ACCESS-OM2's range within ~5 years. So every step of a free run ends
with one step of **horizontal smoothing** of the predicted state (`GridScaleDissipation`): the emulator's counterpart
of the explicit viscosity and filters of dynamical models.

**What is smoothed.** The state is six 2-D fields on the 300 × 360 grid: column heat and freshwater content, SST,
SSS, and the surface current $u$, $v$. There is no vertical dimension: the columns are already integrated over depth.
Each field is smoothed as its [z-score](data.md#z-scores), $z = (x - \bar x)/s$: the variable $x$ minus its
climatology $\bar x$, over its standard deviation $s$, at each cell. (Here $z$ is that normalised variable, not
depth.)

**How.** One explicit step of the 5-point Laplacian on the model grid. With $i, j$ the longitude and latitude indices
of a cell,

$$
z_{i,j} \;\leftarrow\; z_{i,j} + \kappa \sum_{(i',j') \in N(i,j)} \left( z_{i',j'} - z_{i,j} \right),
$$

where $N(i,j)$ is the set of the cell's east, west, north and south neighbours that are ocean. So:

- nothing crosses a coastline; longitude is periodic; the southern and northern edges (the tripole fold included)
  are walls;
- it works in grid cells, not metres: it ignores cell sizes, so it damps the grid's own scale wherever the grid is;
- each exchange between two cells is symmetric, so the sum of every z-score over the ocean cells is unchanged.

**The coefficient $\kappa$** is dimensionless: the fraction of each neighbour difference removed per step, not a
diffusivity in m² s⁻¹. The grid-scale checkerboard is multiplied by $1 - 8\kappa$ per step, so the step damps every
scale without overshoot (no sign flip of the checkerboard) for $\kappa \le 1/8$, and is unstable above $1/4$.

- Monthly emulators: $\kappa = 0.04$ per monthly step, on all six fields, applied before the budget constraint. At
  0.04 the CRPS network's worst cells stay bounded over 50 years; the step changes ACCESS-OM2's own monthly states by
  2–8% of their true monthly change at zonal wavenumbers below 90.
- Daily emulator: $\kappa = 0.0013$ per daily step (the monthly value spread over ~30 steps; not yet tuned), on the
  four surface fields only. The columns are left alone: their z-score sums are unchanged, but their physical ocean
  totals ($\sum$ area × $(\bar x + s z)$, with $s$ and the area differing between cells) would change, and the totals
  must follow the fluxes exactly.

Training does not use it.

## Exact budgets

See [global budgets](../physics/budgets.md): whatever the network does, the ocean totals follow the coupled fluxes.
