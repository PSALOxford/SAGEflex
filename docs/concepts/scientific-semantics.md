# Scientific semantics

This page defines the shared physical and learning conventions used by the
maintained grid environments. Environment-specific differences are listed in
{doc}`../reference/environments`.

## Power, energy, and signs

Active power uses kW and follows the meter-load convention:

- positive means consumption or import;
- negative means generation or export.

Reactive power uses kVAr with positive import. Distribution voltage magnitude
uses per unit (p.u.), line current uses A, and transmission line flow uses MVA.
Energy over one regular step is power multiplied by `dt` in hours.

For one agent meter,

$$
P_{a,t} = \sum_{d\in\mathcal D_a} P_{d,t},
$$

where passive demand is positive, passive solar is negative, a battery uses
its actual signed terminal power, a heat pump consumes positive power, and
generator production is negative.

## Tariff and physical cost

The agent tariff is applied once after all owned devices are aggregated:

$$
C^{\mathrm{energy}}_{a,t} = \Delta t\left[
\max(P_{a,t},0)c^{\mathrm{import}}_{a,t}
-\max(-P_{a,t},0)c^{\mathrm{export}}_{a,t}
\right].
$$

Power is kW, price is GBP/kWh, and $\Delta t$ is hours, so the result is GBP
per step. Device-local degradation, comfort, or generator costs are added
separately. `TimeStep.costs.raw_agent` retains physical-unit agent costs;
the normalized field is the learner-facing scaling.

If $\bar P$ is the mean configured maximum power over controllable devices
(guarded below by $10^{-6}$ kW), the built-in learner scale is

$$
\widetilde C_{a,t}=200\,C_{a,t}/\bar P.
$$

This is an explicit optimization scaling, not another physical unit or a
claim that costs are comparable across differently configured systems.

## Reward is not cost and cost is not a guarantee

The built-in `GridEnv` reward is

$$
r_{a,t} = -\frac{\widetilde C_{a,t}}{1000}
- C^{\mathrm{failure}}_t.
$$

Constraint signals remain separate. A soft-constrained algorithm adds fixed
penalties in its learning objective. A primal-dual algorithm updates
multipliers. Neither mechanism projects, shields, or verifies an action, and
neither provides a formal guarantee that a rollout is feasible.

## Constraint values

Each named constraint exposes four related quantities:

| Quantity | Meaning |
| --- | --- |
| raw violation | non-negative physical-unit exceedance |
| normalized violation | non-negative learner-facing scale |
| signed margin | positive when violated, non-positive when feasible |
| applicability | whether that agent/constraint pair exists |

Agent constraint leaves have shape `float32 (A,)`; global leaves are float32
scalars. Applicability leaves are bool with the corresponding shape. Absent
device constraints are masked rather than treated as measured zero violations.

For a device signed margin $m_d$, the corresponding raw violation is
$\max(m_d,0)$. If an agent owns several devices with the same named
constraint, its violations are **summed**, while its signed margin is the
maximum (worst) device margin. Thus slack from one device cannot cancel a
violation from another. Normalized values use the same aggregation after each
device applies the exact scale in {doc}`../reference/devices`.

Global constraints use the environment-specific scales in
{doc}`../reference/environments`. For one valid transition, the evaluator's
summary contribution is

$$
V_t=\sum_k\frac{\sum_a \widetilde v_{a,k,t}}
{N_k}+\sum_g\widetilde v_{g,t},
$$

after replacing inapplicable entries by zero. Here $N_k$ is the total number
of configured devices that expose agent constraint $k$, and each
$\widetilde v$ is already scaled for learning. An episode records $\sum_t V_t$;
`normalized_constraint_violation_mean` is the arithmetic mean of that episode
total over evaluated episodes. It is therefore a unit-mixed optimization
diagnostic, not a dimensionless physical quantity, event frequency, or safety
certificate. In particular, the current `soc_step` scale divides kWh by kW
and episode length, so its numerical value retains an hours factor and changes
with temporal resolution. Raw constraint KPIs remain the quantities for
physical interpretation.

The maintained device constraints are battery state-of-charge step/end,
heat-pump temperature step/end, and generator ramp. HEMS adds substation
capacity. DistNet adds voltage. TransDistNet adds distribution voltage,
transmission voltage, and optional transmission line flow. Solver failure is a
separate status, termination, telemetry, and evaluation KPI rather than a
trainable constraint. Distribution line current is telemetry available to
custom research logic, not a built-in constraint.

## Transition and episode boundaries

`reset` returns `first=True`, zero reward/cost/constraint values, and
`discount=1`. A normal step returns `first=False`.

- `terminated=True` means the environment's task condition ended the episode;
  the default grid condition is network-solver failure.
- `truncated=True` means the fixed episode horizon has been reached.
- either boundary sets `discount=0`.

The environment step never auto-resets and never substitutes stale successful
physics after solver failure.

## Profile clocks and information availability

All maintained datasets use a regular clock. Config declares physical `hours`
and `dt` in hours; `episode_length` is derived exactly as `hours / dt`.
The manifest must satisfy `interval_seconds / 3600 == dt`, and its timeline
must divide into complete episodes.

At action time $t$, observations contain the current profile values and current
physical state. The action advances device and network physics, and the next
state receives the next profile row. Evaluation plots place power on the
interval and end-of-step state at the interval boundary.

## Precision and validity domain

Environment/device runtime arrays and public network inputs/outputs are
float32; discrete actions and integer indices are int32. The copper-plate
calculation is float32. Built-in distribution and transmission power-flow
solvers explicitly require float64/complex128 internally and therefore enable
JAX x64 when the solver is constructed. Solver modules do not change process
precision merely by being imported. Training prints the resolved network
precision, and the run artifact records both the declared solver boundary and
the effective process-level `jax_enable_x64` state.

Enabling x64 changes numerical precision and cost but is not a GPU determinism
switch. Build-time validation rejects non-finite parameters, incompatible
shapes, unsupported action domains, and conservative numerical bounds that
cannot remain finite at the public float32 boundary.

The supplied device and network models are research approximations. Use their
documented parameter domains and validate a custom model against an independent
physical case before treating its outputs as evidence.

The current built-in device defaults are software reference parameters, not a
calibrated asset catalogue, and the repository records no external validation
study for them. Cite the exact SAGEflex commit and run artifact when using
these equations; cite a separate physical source whenever an experiment
replaces or calibrates their parameters.

## Next step

Use {doc}`../reference/environments`, {doc}`../reference/devices`, and
{doc}`../reference/networks` for the model-specific contracts.
