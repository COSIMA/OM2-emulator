# The coupler

The coupler computes the surface fluxes the emulated ocean receives (net heat, freshwater and wind stress)
**the way ACCESS-OM2 computes them**, from the JRA55-do atmosphere, the prescribed sea ice and the emulator's own
surface. It contains no neural network.

## Construction

Of everything the ocean receives, only part depends on the ocean surface: the open-ocean turbulent fluxes, the
upward longwave and the wind stress (through the SST and the surface current), and MOM's salinity restoring
(through the SSS). Downward radiation, rain, snow, runoff, the sea-ice terms and frazil do not. So for every step

$$
F \;=\; F_\text{OM2} \;-\; B(\text{OM2's surface}) \;+\; B(\text{emulator's surface}) \;+\; R(\text{emulator's SSS})
$$

where $F_\text{OM2}$ is ACCESS-OM2's own flux, $B$ the surface-dependent part and $R$ the salinity restoring. On
ACCESS-OM2's own surface the coupler returns ACCESS-OM2's flux; when the emulator's surface differs, the flux
responds exactly as ACCESS-OM2's formulae would.

$B(\text{OM2's surface})$ is taken at ACCESS-OM2's surface of the **predicted** step itself (not lagged), so the
remainder $F_\text{OM2} - B$ holds only what does not depend on the surface. Lagged, it would also hold ACCESS-OM2's
own surface change over the step being predicted, which the network learned to read off its forcing.

## The bulk formulae $B$

CICE's `gfdl_ocean_fluxes` → `surface_flux_1d` (`ncar_ocean_fluxes`), the formulae of {cite:t}`LargeYeager2009`, ported
line by line (`coupler.open_ocean_fluxes`).

**Inputs.** From JRA55-do, remapped to the ocean grid with ACCESS-OM2's own weights: the near-surface air
temperature $T_a$ and specific humidity $q_a$, the wind $\mathbf u_a$ and the sea-level pressure; the formulae take
them all at 10 m, as ACCESS-OM2 does. From the emulator: the SST (in K) and the surface current $\mathbf u_o$.

**Wind speed.** The air moves relative to the ocean surface with

$$
\Delta\mathbf u_{o\to a} = \mathbf u_o - \mathbf u_a,
\qquad
W = \sqrt{|\Delta\mathbf u_{o\to a}|^2 + U_\text{gust}^2}, \quad U_\text{gust} = 1\ \text{m s}^{-1}.
$$

$W$, not $|\Delta\mathbf u_{o\to a}|$, is the speed in every formula below. The gust $U_\text{gust}$ (`GUST`) stands
for the wind variability within a record that the mean wind misses: it keeps $W \geq 1$ m s⁻¹, so the turbulent
fluxes do not vanish in calm air, or where the current moves with the wind. It changes only the speed, never the
direction of the stress.

**Fluxes.** Upward, from the ocean:

$$
Q_\text{sens} = \rho_a\, c_p\, C_H\, W\, (\text{SST} - \theta_a),
\qquad
E = \rho_a\, C_E\, W\, \big[q_s(\text{SST}) - q_a\big],
$$

and the stress on the ocean

$$
\boldsymbol\tau_{a\to o} = \rho_a\, C_D\, W\, (\mathbf u_a - \mathbf u_o) = -\rho_a\, C_D\, W\, \Delta\mathbf u_{o\to a},
$$

with $\rho_a$ the air density, $c_p = 1005$ J kg⁻¹ K⁻¹, $\theta_a$ the air's potential temperature and $q_s$ the
saturation specific humidity at the SST. The transfer coefficients $C_D$, $C_H$, $C_E$ (dimensionless) start from
their Large–Yeager neutral values at 10 m, functions of $W$, and are corrected for stability in two iterations.

**Saturation humidity.** $q_s(\text{SST})$ comes from the saturation vapour pressure $e_s$ at the SST
(`coupler.saturation_vapour_pressure`, GFDL's `compute_es_k`): the Goff–Gratch formula {cite:p}`GoffGratch1946` over
water for $T \geq T_0 = 273.15$ K,

$$
\log_{10} e_w = -7.90298\left(\frac{T_b}{T} - 1\right) + 5.02808\,\log_{10}\frac{T_b}{T}
- 1.3816\times10^{-7}\left[10^{\,11.344\,(1 - T/T_b)} - 1\right]
+ 8.1328\times10^{-3}\left[10^{\,-3.49149\,(T_b/T - 1)} - 1\right] + \log_{10} 101\,324.6,
$$

with $T$ the SST in K, $T_b = 373.15$ K and $e_w$ in Pa; its counterpart over ice ($e_i$) below $T_0 - 20$ K; and
in between the linear blend $e_s = \big[(T_0 - T)\,e_i + (T - T_0 + 20\ \text{K})\,e_w\big] / 20\ \text{K}$. The
ocean is never much colder than $-2$ °C, so this is the water formula, with at most a 10% share of ice near
freezing. (MOM looks $e_s$ up in a 0.1 K table of this function; the port evaluates it.) Then

$$
q_s = \frac{\varepsilon\, e_s}{p - (1 - \varepsilon)\, e_s},
\qquad \varepsilon = \frac{R_d}{R_v} = \frac{287.04\ \text{J kg}^{-1}\,\text{K}^{-1}}{461.50\ \text{J kg}^{-1}\,\text{K}^{-1}} \approx 0.622,
$$

with $p$ the sea-level pressure. There is no factor 0.98 for the lower vapour pressure over salt water: Large and
Yeager include it, ACCESS-OM2's CICE path (`use_mixing_ratio = F`) does not, and the port follows ACCESS-OM2.

**Outputs**, positive into the ocean:

- heat: $-(Q_\text{sens} + L_v E + \sigma\,\text{SST}^4)$, with $L_v = 2.501\times10^{6}$ J kg⁻¹ and the upward
  longwave $\sigma\,\text{SST}^4$ ($\sigma = 5.67\times10^{-8}$ W m⁻² K⁻⁴);
- freshwater: $-E\,L_v / L_\text{MOM}$, as MOM receives it ($L_\text{MOM} = 2.500\times10^{6}$ J kg⁻¹: MOM turns
  CICE's latent heat into evaporation with its own value);
- wind stress: $\boldsymbol\tau_{a\to o}$.

Each is multiplied by the open-water fraction $1 - a_\text{ice}$ of the cell: the formulae hold over open water only.
What passes through the ice does not depend on the ocean surface and stays in ACCESS-OM2's own flux $F_\text{OM2}$.

They are evaluated on **every 3-hourly record** and averaged (monthly-mean weather gets the latent heat wrong by
~25 W m⁻², the formulae are that nonlinear). Offline check against MOM's daily output (2010): sensible, latent and
longwave heat and evaporation reproduced with R² = 1.0000.

## Salinity restoring $R$

MOM restores the SSS towards WOA13 (`salt_sfc_restore.nc`) as a salt flux over 21.28 days, under the ice too, with
its global mean removed (`zero_net_salt_restore`). As the freshwater flux it equals:

$$
R = \frac{\rho\,\Delta z_\text{top}\,(\text{SSS} - S_\text{target})}{t_\text{restore}\,S_\text{ref}} - \langle\,\cdot\,\rangle,
\qquad t_\text{restore} = 21.28\ \text{days},\ S_\text{ref} = 35\ \text{psu}
$$

with the target interpolated linearly in time between mid-months, as MOM does. Offline check (1958): R² = 0.999.

## Wind stress under the sea ice (daily step)

ACCESS-OM2's daily output has no wind stress, and CICE's stress on the ocean is saved only monthly. Over open water the
daily stress is $B$. Under the ice it is the stress ACCESS-OM2's ice put on ACCESS-OM2's ocean, **prescribed with
the ice**: CICE's drag law (`dragio = 0.00536`, no turning angle)

$$
\boldsymbol\tau_{i\to o} = -a_\text{ice}\,\rho_w\,c_{io}\,|\Delta\mathbf u_{o\to i}|\,\Delta\mathbf u_{o\to i},
\qquad \Delta\mathbf u_{o\to i} = \mathbf u_o - \mathbf u_i
$$

on ACCESS-OM2's **own** daily ocean and ice velocities and concentration. Its monthly means match CICE's monthly
stress with R² 0.973–0.997 (~10% rms).

Applied to the emulator's own current instead, the drag ran away: prescribed ice cannot be dragged along, so a current
that departs from ACCESS-OM2's meets a quadratically growing stress, once a day, and an early network answered it by
departing further (in the Kara Sea the stress reached 10⁵ forcing stds within five days). In ACCESS-OM2 the ice responds
and CICE recomputes the drag every coupling step; coupled to the interactive CICE ([through
payu](https://github.com/COSIMA/OM2-emulator/issues/70), not yet possible), the emulator would get that feedback back.

## Gradients

The coupler is differentiable. In training, gradients flow from the fluxes back to the SST, current and SSS that made
them, so the network learns how its own surface changes the fluxes it will feel.

## The lag

To predict step $t+1$ the emulator needs the fluxes of $t+1$, which depend on the surface of $t+1$, which it has not
predicted yet. So $B$ uses its surface **anomaly** of step $t$ on the climatology of $t+1$: an explicit coupling
step. ACCESS-OM2 couples explicitly too, but its step is hours.

The cost, measured on ACCESS-OM2's own surface over 2005–2018:

| Step | Global-mean bias, heat | Global-mean bias, freshwater |
|---|---|---|
| month | −0.9 W m⁻² | −7 kg m⁻² yr⁻¹ |
| day | −0.62 W m⁻² | −5.6 kg m⁻² yr⁻¹ |
| no lag | 0 | 0 |

Over a step the real SST adjusts to that step's weather (a cold, windy month cools it, which limits its heat loss
and evaporation); the lagged SST has not. ~90% of the monthly bias comes from the SST, mostly September–February in
the tropics and subtropics. Iterating the coupling would remove most of it but would change ACCESS-OM2's coupling
sequence, so it is not done: the emulator must replace MOM in place.
