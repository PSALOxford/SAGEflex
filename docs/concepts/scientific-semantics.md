# The coordination problem

A controller can charge a battery when electricity is cheap. If every
controller does that at once, demand can exceed the site import limit.
On a feeder, the same actions can lower the voltage at a distant bus.

## What the agents control

Agent $i$ chooses an action vector $\mathbf a_{i,t}$ for its devices.
The devices convert these commands into applied powers $\mathbf p_{i,t}$.
The operating cost depends on those powers, the agent’s own net passive
demand $d_{i,t}$ and the tariffs $\tau_{i,t}$.

$$
\min_\pi\ \mathrm{E}_\pi\!\left[
  \sum_t\sum_i C_i(\mathbf p_{i,t},d_{i,t},\tau_{i,t})
\right].
$$

The network sees **all** injections, including passive loads outside the
agents’ meters. Its equations determine which combinations of actions
satisfy the grid limits. Device limits also apply, including requirements
on the final state. A learner can penalise violations without guaranteeing
that the resulting policy satisfies every limit.

[Compare the environments](representative-environments.md) ·
[Constraint definitions](../reference/environments.md) ·
[Learning objectives](../reference/algorithms.md)

## Power, energy, and signs

Active power uses kW and follows the meter-load convention:

- positive means consumption or import;
- negative means generation or export.

Reactive power uses kVAr with positive import. Distribution voltage magnitude
uses per unit (p.u.), line current uses A, and transmission limits can use apparent
power in MVA or current in A.
Energy over one regular step is power multiplied by `dt` in hours.

For one agent meter,

$$
P_{a,t} = \sum_{d\inD_a} P_{d,t},
$$

where passive demand is positive, passive solar is negative, a battery uses
its actual signed terminal power, a heat pump consumes positive power, and
generator production is negative.

## Tariff and physical cost

SAGEflex sums the power of an agent's devices, then applies the agent tariff once:

$$
C^{\mathrm{energy}}_{a,t} = \Delta t\left[
\max(P_{a,t},0)c^{\mathrm{import}}_{a,t}
-\max(-P_{a,t},0)c^{\mathrm{export}}_{a,t}
\right].
$$

Power is kW, price is GBP/kWh, and $\Delta t$ is hours, so the result is GBP
per step. Device degradation and generator fuel costs enter separately.
The heat pump’s comfort range is a constraint. `TimeStep.costs.raw_agent` stores agent costs in physical units.
The normalized field stores the scaled costs used for learning.

If $\bar P$ is the mean configured maximum power over controllable devices
(guarded below by $10^{-6}$ kW), the built-in learner scale is

$$
\widetilde C_{a,t}=200\,C_{a,t}/\bar P.
$$

This scale is used for optimization. It does not define another physical unit.
Do not assume that scaled costs are comparable between different system configurations.

## Reward is not cost and cost is not a guarantee

The built-in `GridEnv` reward is

$$
r_{a,t} = -\frac{\widetilde C_{a,t}}{1000}
- C^{\mathrm{failure}}_t.
$$

Constraint signals remain separate. Standard algorithms apply fixed penalties.
Primal-dual algorithms update multipliers. The validation criterion only ranks
saved policies. It cannot enforce physical feasibility during training or
guarantee that a rollout satisfies all constraints.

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
constraint, SAGEflex **sums** their violations. It uses the maximum device
margin as the agent's signed margin. A feasible device cannot cancel another
device's violation. Normalized values use the same aggregation after each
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
total over evaluated episodes. This metric combines optimization signals with
different units. It is not a dimensionless physical quantity, an event frequency,
or a safety certificate.

The current `soc_step` scale divides kWh by kW and episode length.
Its numerical value retains an hours factor and changes with time resolution.
Use raw constraint KPIs to interpret physical violations.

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

The environment step never auto-resets. After solver failure, it does not use
an earlier successful solution as if the current solve had succeeded.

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
