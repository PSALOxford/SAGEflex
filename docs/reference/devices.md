# Device model contracts

Built-in device blocks are grouped by exact state/action signature and stepped
with JAX arrays. Configured order determines action and observation order.
Common power is kW, energy is kWh, temperatures are °C, and `dt` is hours.

To model other devices, [define a device](../how-to/add-device.md) with
its own dynamics and constraints, as in the [EV charging project](../tutorials/4_customisation.md).

Device construction keeps typed parameter arrays on the host until batch
packing. Runtime device plans contain JAX arrays. Built-in controllable blocks
returned by `from_config` remain PyTrees usable in eager calls, `jit`, `vmap`,
and gradient transforms; construction runs outside those transforms.

| Type | Control/state | Meter sign | Profiles | Constraints |
| --- | --- | --- | --- | --- |
| `demand` | passive/stateless | `+ peak_power_kW × demand` | unitless demand `[0,1]` | none |
| `solar` | passive/stateless | `- peak_power_kW × solar` | unitless solar `[0,1]` | none |
| `battery` | charge/discharge; SoC kWh | charge positive, discharge negative | none | `soc_step`, terminal `soc_end` |
| `heat_pump` | electrical duty; indoor °C | consumption positive | outdoor °C | `temp_step`, terminal `temp_end` |
| `gen` | active-power setpoint; previous kW | generation negative | none | `gen_ramp` |

## Common control fields

Every controllable built-in accepts the following static fields. Unknown keys
are rejected at build time.

| Field | Default | Valid values | Meaning |
| --- | ---: | --- | --- |
| `action_dim` | `1` | exactly integer `1` | Number of control components for this built-in device instance. |
| `action_type` | environment default | `continuous`, `discrete` | Continuous uses float32 `[-1,1]`; discrete uses integer bins. |
| `discrete_action_bins` | `5` | integer ≥ 2 | Number of evenly spaced discrete commands; ignored by continuous policies. |
| `device_safe_clipping` | `True` | Boolean | If true, adjust a valid device command for local SOC, ramp, or achievable thermal limits; if false, apply that command directly to the corresponding idealised transition. Action decoding, nameplate bounds, and local constraint reporting apply in both cases. This does not enforce network constraints or provide a system-level safety guarantee. |

`device_name` is required and unique within its agent. `net_index` is optional
placement metadata. Environment-level `capacity_scale` multiplies battery
power/energy ratings, generator limits, and heat-pump rated power exactly once.

## Battery

A continuous action maps `[-1,1]` to `[-max_power,+max_power]`; discrete bins
span the same interval. Positive power charges. With linear efficiencies,

$$
E_{t+1}^{*}=E_t+P_t\,\eta(P_t)\,\Delta t,
\qquad
\eta(P)=\begin{cases}\eta_c & P\ge0\\1/\eta_d&P<0.\end{cases}
$$

`device_safe_clipping=True` clips accepted energy to `[0, capacity]` and reports the
corresponding achievable meter power. The step margin is nevertheless computed
from the unclipped proposal so learning still sees the attempted violation.
`soc_end` applies only on the final transition. Local cost is absolute energy
throughput times `deg_cost_coeff`.

| Battery field | Default | Unit/valid domain |
| --- | ---: | --- |
| `capacity` | `10.0` | kWh, positive |
| `max_power` | `0.5 × capacity` | kW, positive |
| `end_soc_target` | `0.5 × capacity` | kWh, in `[0, capacity]` |
| `charge_eff`, `discharge_eff` | `0.95`, `0.95` | fractions in `(0,1]`; active in linear mode |
| `deg_cost_coeff` | `0.005` | cost per kWh throughput, non-negative |
| `use_nonlinear_efficiency` | `False` | Boolean |
| `eta_1_chg`, `eta_0_chg` | `90.0`, `30.0` | percent efficiencies in nonlinear mode |
| `eta_1_dis`, `eta_0_dis` | `90.0`, `40.0` | percent efficiencies in nonlinear mode |
| `k_chg`, `k_dis` | `5.0`, `5.0` | positive dimensionless curve-shape parameters |

## Heat pump

Actions map to duty `[0,1]` and then electrical power `[0,p_rated]`. The
single-zone RC update is

$$
T_{t+1}^{*}=T_t+\frac{\Delta t}{C}
\left(\frac{T_{out,t}-T_t}{R}+COP\,P_t\right).
$$

With `device_safe_clipping=True`, the heating-only actuator may increase power
to avoid falling below the comfort band and may reduce commanded heating to
avoid crossing its upper edge, but electrical power always remains in
`[0, p_rated]`. Passive thermal dynamics can still carry the room above the
comfort band; the implementation does not invent negative power or implicit
cooling to clamp it back. The constraint signal retains the commanded,
unclipped temperature proposal under either clipping setting. The terminal
target is checked only on the final transition. This is a first-order thermal
approximation, not a building certification model.

| Heat-pump field | Default | Unit/valid domain |
| --- | ---: | --- |
| `p_rated` | `5.6` | kW electrical, positive |
| `p_rated_ref` | `5.6` | kW reference rating, positive |
| `c_th` | `2.0` | kWh/°C at the reference rating, positive |
| `r_th` | `2.0` | °C/kW at the reference rating, positive |
| `cop` | `2.25` | coefficient of performance, positive |
| `theta_r` | `20.0` | °C comfort setpoint |
| `deadband` | `1.0` | °C half-width, positive |
| `end_temp_target` | `theta_r` | °C terminal target |
| `deg_cost_coeff` | `0.005` | cost per kWh electrical throughput, non-negative |

The builder scales only `p_rated`; it adjusts the effective `C` and `R` from
the reference rating and rejects `dt/(R C) > 1`, where the explicit discrete
RC update would leave its documented stable convex domain.

## Generator

Actions map to `[p_min,p_max]`. With `device_safe_clipping=True`, the requested
change is clipped by `ramp_up × p_max × dt` and `ramp_down × p_max × dt`;
false applies the target directly. Both modes report the attempted ramp
violation. Fuel cost is a linear-plus-normalized-quadratic function of
generated energy. Generation reduces meter net load.

| Generator field | Default | Unit/valid domain |
| --- | ---: | --- |
| `p_min`, `p_max` | `0.0`, `10.0` | kW with `0 ≤ p_min < p_max` |
| `ramp_up`, `ramp_down` | `1.0`, `1.0` | fraction of `p_max` per hour, non-negative and not both zero |
| `cost_coeff_linear` | `0.0916` | linear cost per kWh, non-negative |
| `cost_coeff_quad` | `0.01` | coefficient on power × normalized power × hours, non-negative |

## Passive profiles

Demand and solar source values are dimensionless shapes. Their device
`peak_power_kW` performs the physical scaling, keeping one dataset reusable
across capacities. Passive devices have no action, dynamic state, or local
constraint. `peak_power_kW` is required, positive, and measured in kW for both
`demand` and `solar`.

## Constraint equations and learner scales

Let $[x]_+=\max(x,0)$ and define the two-sided signed margin

$$
M(a,b)=\begin{cases}[a]_+ + [b]_+,&[a]_+ + [b]_+>0,\\
\max(a,b),&\text{otherwise}.\end{cases}
$$

Positive means violated and non-positive means feasible. With episode length
$L$ and a final-transition indicator $I_T$, built-in device margins are:

| Name | raw signed margin $m$ | normalized signed margin |
| --- | --- | --- |
| `soc_step` | $M(E^*-C,-E^*)$ kWh | $m/(P_{max}L)$ |
| `soc_end` | $(E_{target}-E_{next})I_T$ kWh | $m/s_E$, where $s_E=E_{target}$ if positive, otherwise $C$ |
| `temp_step` | $M(T_{set}-\delta-T^*,T^*-T_{set}-\delta)$ °C | $m/(\delta L)$ |
| `temp_end` | $(T_{target}-T_{next})I_T$ °C | $m/\delta$ |
| `gen_ramp` | $M(\Delta P-r_{up}P_{max}\Delta t,-\Delta P-r_{down}P_{max}\Delta t)$ kW | $m/[\tfrac12(r_{up}+r_{down})P_{max}L]$ |

$E^*$ and $T^*$ are the unclipped proposed next states, so device-local
clipping does not hide attempted violations. Generator ramp margins likewise
use the requested output change whether clipping is enabled or disabled. A
violation is `relu(margin)`; aggregation across devices is specified in
{doc}`../concepts/scientific-semantics`.

These normalizations are optimization choices, not conversions to a shared
dimensionless physical unit. For example, `soc_step` divides kWh by kW and
episode length, so it retains an hours factor and depends on timestep/horizon
choices. Raw margins and violations remain the quantities to report for
physical interpretation.

## Model provenance

The equations and validated parameter domains above are the authoritative
software contracts for the built-ins. Their defaults are reference values,
not claims of calibration to a named battery, building, or generator. No
external asset-validation citation is currently recorded in the repository;
an empirical study should cite its own parameter source and the exact SAGEflex
commit recorded by the run bundle.

## Extension contract

A new type declares one `DeviceSpec`, including its `ProfileSchema` when it
uses external data, numerical bounds, state/telemetry fields, action dimension,
constraints, and a pure block implementation. Follow {doc}`../how-to/add-device`;
do not add a provider-side device whitelist.
