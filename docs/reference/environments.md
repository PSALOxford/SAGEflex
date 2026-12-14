# Environments

Each agent controls devices behind a meter. A transition advances device
physics, sums meter powers, solves the network and returns the next
state and learning signals.

[Compare battery dispatch](../concepts/representative-environments.md#battery-dispatch) ·
[Reset and step](environment-contract.md) · [Device equations](devices.md)

| Environment | System boundary | Network order | Global constraints |
| --- | --- | --- | --- |
| `HEMS` | Agent meters behind one aggregate connection | Sum meter P/Q in a copper plate | forward/reverse substation capacity |
| `DistNetEnv` | Agent meters placed on one unbalanced three-phase feeder | Feeder power flow | worst bus-voltage excursion |
| `TransDistNetEnv` | One or more feeders, each embedded at a distinct transmission bus | Independent distribution solves, then one transmission solve | distribution voltage; transmission voltage; optional MVA or branch-current limits |

## Shared agent and device boundary

One logical agent owns an ordered set of devices and one meter. Passive demand
adds positive load; solar and generators reduce net load; battery charging and
heat-pump consumption add load. Tariffs are applied once at the agent meter.
Every agent must own at least one controllable device.

The environment reward is negative normalized operating cost, minus an optional
solver-failure penalty. Named constraint signals are not included in that reward.
Algorithms may form their own objective with fixed penalties or projected
primal-dual multipliers. Neither is a hard real-world safety mechanism.
Solver convergence is reported separately through status, termination,
telemetry, and evaluation solver KPIs; it is not a trainable constraint signal.

### Global constraint scales

Let $L$ be the episode length in steps, $[x]_+=\max(x,0)$, and

$$
B(a,b)=\begin{cases}[a]_+ + [b]_+,&a>0\ \text{or}\ b>0,\\
\max(a,b),&\text{otherwise}.\end{cases}
$$

Each environment computes the raw signed margin below, takes its positive part
for the violation, and divides both by the same learner scale:

| Environment signal | Raw signed margin $m$ | Learner scale $s$ |
| --- | --- | --- |
| HEMS `substation` | $B(P_{sub}-P_{import}^{max},-P_{sub}-P_{export}^{max})$ kW | $L\,\max(P_{import}^{max},P_{export}^{max},10^{-6}\ \mathrm{kW})$ |
| DistNet `voltage` | $B(\max_i(v_{min}-v_i),\max_i(v_i-v_{max}))$ pu | $L(v_{max}-v_{min})/2$ |
| TransDistNet `distribution_voltage` | the same $B$ expression over feeder voltages and bounds, in pu | $L(v_{max}^{D}-v_{min}^{D})/2$ for a common band; per-feeder bands below |
| TransDistNet `transmission_voltage` | the same $B$ expression over constrained transmission buses and bounds, in pu | $L(v_{max}^{T}-v_{min}^{T})/2$ |
| TransDistNet `transmission_lineflow` | $F_{max,observed}-F_{limit}$ in MVA | $\max(LF_{limit},10^{-6}\ \mathrm{MVA})$ |

The normalized signed margin is $m/s$ and the normalized violation is
$[m]_+/s$. Thus simultaneous under- and over-voltage at different buses adds
the two positive excursions. The line-flow row is applicable only when
$F_{limit}>0$ and the
transmission solve converges; when disabled, its margin and violation are zero.
Voltage constraints are inapplicable after the corresponding failed solve.
If an injected coupled network uses different distribution voltage bands, define
$d_f=v_{min,f}-\min_i v_{f,i}$, $u_f=\max_i v_{f,i}-v_{max,f}$, and
$s_f=L(v_{max,f}-v_{min,f})/2$ for each feeder's energised phases. The raw
signed margin is $B(\max_f d_f,\max_f u_f)$; the normalized signed margin is
$B(\max_f(d_f/s_f),\max_f(u_f/s_f))$. Violations are their positive parts.
Thus an undervoltage on one feeder and an overvoltage on another both count;
identical bands reduce to the common-band formula above.

In current mode the separate `transmission_current` signal is
$[\max_{b,e}(I_{b,e}/I^{max}_{b,e}-1)]_+/L$, with branch $b$ and end
$e\in\{\mathrm{from},\mathrm{to}\}$. Its signed margin omits the positive
part. Raw `transmission_current_A` instead reports
$[\max_{b,e}(I_{b,e}-I^{max}_{b,e})]_+$ in A. Different limits mean
the worst relative and worst absolute overload need not be on the same branch.
The separate solver report remains available even when no solver-failure
penalty is configured. These scales are optimization choices rather than
changes of physical unit.

## HEMS

Purpose
: Fast aggregate coordination studies without voltage or power-flow detail.

Physics
: The copper plate sums import-positive meter injections. It reports a unit
  voltage and always converges for finite validated inputs.

Constraint
: Import violation is `relu(P_sub - P_import_max)`; reverse-flow violation is
  `relu(-P_sub - P_export_max)`. Their sum is `substation_kW`.

Important parameters
: `substation_import_limit` and `substation_export_limit` are kW before
  `capacity_scale`; voltage/line fields exist for the common interface but do
  not create HEMS power-flow physics.

Limitation
: Homes have no feeder location or voltage coupling.

### HEMS parameters

| Field | Default | Unit | Meaning |
| --- | ---: | --- | --- |
| `substation_import_limit` | `10.0` | kW | Maximum import before `substation_kW` becomes positive. |
| `substation_export_limit` | `8.0` | kW | Maximum export magnitude before violation. |
| `capacity_scale` | `1.0` | dimensionless | Multiplies controllable-device power and energy ratings at build time. |
| `solver_failure_penalty` | `0.0` | normalized reward penalty | Optional dimensionless penalty subtracted from reward after non-convergence. It is not added to physical/economic cost. The built-in copper plate converges for finite validated input. |
| `v_min`, `v_max` | `0.95`, `1.05` | pu | Common-interface fields; HEMS does not solve bus voltages. |
| `line_amp_limit` | `300.0` | A | Common-interface field; HEMS has no line-current constraint. |

## DistNetEnv

Purpose
: Distribution-voltage coordination with explicit agent-to-bus placement and
  network-owned fixed demand.

Physics
: An unbalanced three-phase feeder receives each meter's active and reactive
  injection. The built-in network uses one Z-bus equation with either a stored
  dense inverse or sparse-Y linear solves. The derivative choice is separate.

Constraint
: `voltage_pu` is the worst excursion outside `[v_min, v_max]` over valid bus
  phases. It is applicable only when the feeder solve converges. Solver failure
  remains visible through status, termination, telemetry, and evaluation KPIs,
  not through the learning constraint dictionary.

Telemetry only
: Line currents are reported in A and `line_amp_limit` is available to custom
  research logic, but the built-in task does **not** impose a line-current
  constraint.

Limitation
: The feeder model and supported named networks define the validity domain;
  successful convergence is not guaranteed for arbitrary injections.

### DistNetEnv parameters

| Field | Default | Unit | Meaning |
| --- | ---: | --- | --- |
| `v_min`, `v_max` | `0.95`, `1.05` | pu | Inclusive feeder-voltage operating band. |
| `line_amp_limit` | `300.0` | A | Telemetry/customization reference only; it does not activate a built-in constraint. |
| `feeder_base_load_scale` | `0.2` | dimensionless | Multiplier on the feeder's fixed base injections. |
| `distribution_power_flow` | `"implicit_zbus"` | — | `explicit_zbus` stores dense Z; `implicit_zbus` retains sparse Y and solves for each fixed-point update. |
| `distribution_linear_solver` | `"native_lu"` | — | Linear solver used by sparse-Y forward updates and implicit adjoints. With `explicit_zbus + unrolled`, no iterative solve occurs and this field does not affect the numerical path. cuDSS requires `implicit_zbus`. |
| `distribution_derivative` | `"implicit"` | — | Reverse mode: converged-root `implicit` VJP, or the fixed-step `unrolled` trace with `explicit_zbus`. `implicit_zbus + unrolled` is unsupported. |
| `capacity_scale` | `None` | dimensionless | `None` selects the named feeder's registered device-capacity scale; otherwise a positive explicit multiplier. |
| `solver_failure_penalty` | `0.0` | normalized reward penalty | Optional dimensionless penalty subtracted from reward when the feeder solve fails; it is not physical/economic cost. Failure remains visible through status, termination, telemetry, and evaluation solver KPIs. |

## TransDistNetEnv

Purpose
: Study how grid-edge flexibility propagates through a feeder into a larger
  transmission network.

Coupling
: Each distribution feeder is solved independently first. Its slack **active power** is
  embedded one-way at its configured transmission PV-type bus; the
  transmission model resolves its own reactive balance. Transmission state
  does not feed back into the feeder solve.

Constraints
: Distribution voltage and transmission PQ-bus voltage use their own pu
  bounds. Distribution voltage considers every energised phase across all
  feeders. Transmission can constrain a uniform MVA limit (legacy mode) or
  both ends of every branch against their own ampere limits. The overall
  solver status reports failure of any feeder or the transmission solve.

Limitation
: This is one-way active-power coupling, not a co-simulation fixed point or a
  fully bidirectional transmission-distribution model.

### TransDistNetEnv parameters

The distribution-side fields and defaults are identical to `DistNetEnv`.
These additional `environment_parameters` fields control the transmission constraints:

| Field | Default | Unit | Meaning |
| --- | ---: | --- | --- |
| `transmission_v_min`, `transmission_v_max` | `0.94`, `1.06` | pu | Inclusive PQ-bus voltage band. |
| `transmission_line_mva_limit` | `None` | MVA | Positive value activates the line-flow constraint; `None` disables it. |
| `transmission_line_constraint` | `"mva"` | — | Static `"mva"` or `"current"`; selects `transmission_lineflow` or `transmission_current`. These modes are mutually exclusive. |
| `transmission_line_current_limits_A` | `None` | A | Current mode: tuple `(N_line,)` applies the same ampere limit at both ends, or `(N_line, 2)` specifies from/to separately, in case branch order. Experiment configs require finite positive values. `None` derives limits from case `RATE_A` at each end's base kV; zero ratings are unrated. Requires positive base kV and at least one rated end. |
| `transmission_linear_solver` | `"native_lu"` | — | `native_lu` for direct Newton and adjoint solves; CPU `sparsax_klu` and optional `spineax_cudss` are direct alternatives. `native_gmres` and `native_bicgstab` are slower Krylov prototypes requiring better preconditioning. |

The constructor also accepts static network-build arguments through
`environment_options`:

| Field | Default | Meaning |
| --- | ---: | --- |
| `transmission_case` | `"case14"` | `case14` is bundled; `case30`, `case118`, `case300` retain PYPOWER data. Other names use zero-argument pandapower factories (`power-flow` extra). |
| `transmission_connection_bus` | `10` | Bus where feeder active power is embedded. |
| `transmission_max_iterations` | `100` | Maximum Newton updates. The residual-controlled loop stops earlier when `transmission_tolerance` is met, and solver telemetry reports the actual count. |
| `transmission_power_scale` | `None` | `None` derives a compatible scale from the coupled setup; otherwise an explicit positive multiplier. |
| `transmission_tolerance` | `1e-5` | Convergence tolerance for the transmission solve. |
| `distribution_feeders` | `None` | Static tuple of `DistributionFeeder` definitions. `None` retains the single-feeder arguments above; explicit definitions replace their connection/scale settings. |

These cases can be used in ordinary training configs, not only solver
benchmarks. `transmission_connection_bus` is the case's **external bus ID**;
choose a non-slack bus with existing fixed demand. For example, case30 can use
bus 10, while case118 can use bus 2. Changing case or connection bus also changes
the network-owned profile targets: initialize and verify a compatible data
package with that config. No convergence guarantee follows from the case name;
inspect solver status at your intended operating points.

Existing PV/slack buses use online-generator voltage setpoints (`gen.VG`).
A load bus newly converted to a feeder connection uses its case `bus.VM`.
These are fixed voltage conditions, not just Newton initial guesses.

### Multiple feeders and current limits (experimental)

Import `DistributionFeeder` from `sageflex.envs.trans_distnet_env` and list it
under `environment_options["distribution_feeders"]`. Each entry declares
`name: str`, `agents: tuple[str, ...]`, `transmission_bus: int`,
`network_name: str = "ieee13"`, and `power_scale: float | None = None`.
Each configured agent belongs to exactly one non-empty feeder; connection buses
are distinct. A device's `net_index` remains **local to that feeder**.
Set `capacity_scale` explicitly when designing a new multi-feeder fleet.

`environment_options["network_seed"]` controls random meter placement (default
`42`), independently of the training and profile-assignment seeds. Feeder $f$
uses `(network_seed + f) % 2**32`, with zero-based $f$ and the original seed in
`[0, 2**32 - 1]`. Explicit device `net_index` values are preserved.

Equal topology/agent-count groups use `vmap`; unequal groups retain exact sizes
without padding. The concatenated phase/line arrays follow feeder order, while
meter voltages retain global agent order. Network state retains one state per
feeder. Feeder imports $P_f$ enter separate transmission rows as
$s_f P_f/1000$ MW; `power_scale` is a modelling gain, not a unit conversion.
The public substation P/Q is the sum of **unscaled** feeder slack powers.

`distribution_demand` targets become `A/phase_4`, etc.; they still use one
reusable profile library. Assigning with replacement fixes each target's ID
once for the full timeline. `transmission_demand` excludes all replaced buses.
If every transmission load is replaced, this group is omitted: no
`transmission_demand` CSV or network assignment is required.
Changing the feeder count does not require new CSVs when the existing package
supports the configured assignment modes.

For balanced transmission, $I_A=|I_{pu}|S_{base,\mathrm{MVA}}1000/
(\sqrt{3}V_{base,\mathrm{kV}})$. Currents include branch shunts and transformer
ratios through the branch admittance matrices. Converted `RATE_A` limits are
**nominal-voltage equivalents of MVA ratings**, not measured thermal ampacities;
current and MVA constraints differ away from nominal voltage. The bundled
case14 has no positive base kV and cannot supply ampere constraints. case30 does.
Unrated case branches use infinite limits internally. Do not put `float("inf")`
in experiment configs: the reproducible artifact format rejects non-finite
configuration numbers. Internal solver limits and serialized inputs are
different boundaries.

Dispatch telemetry includes `feeder_p_kW`, `feeder_voltage_min_pu`,
`feeder_voltage_max_pu`, `feeder_converged`, each `(F,)` per step; in current
mode, `transmission_line_current_A` and `transmission_line_loading` are
`(N_line, 2)` float32. `plot-dispatch` shows feeder imports/voltage ranges and
the worst two-ended current loading. The topology animation renders the
transmission mesh and all configured distribution feeders.

Use {doc}`../reproducibility/joint-constraints` for the current five-feeder
validation example, or the smaller {download}`three-feeder configuration <../../conf/trans_distnet/prdl_gradmap_three_feeders.py>`
with {doc}`../reproducibility/multiple-feeders`. This model still has no
transmission-to-feeder voltage feedback, generator reactive limits, dedicated
shield, or formal feasibility guarantee.

## Randomness and precision

Reset keys perturb supported initial device states. Data membership and held-
out ordering do not depend on those keys. Public runtime arrays use float32;
the distribution and transmission solvers use declared float64/complex128
internals. GPU reductions and compiler choices can produce statistically
meaningful run-to-run variation; see {doc}`../reproducibility/hardware-variation`.
The optional cuDSS path requires CUDA 13 and does not fall back when unavailable.

## Constructors and shared methods

```{eval-rst}
.. autoclass:: sageflex.envs.HEMS

.. autoclass:: sageflex.envs.DistNetEnv

.. autoclass:: sageflex.envs.TransDistNetEnv
```

The shared constructor parameters and callable methods are in
{doc}`environment-contract`. For physics and numerical units, use
{doc}`devices`, {doc}`networks` and {doc}`../concepts/scientific-semantics`.

```{toctree}
:maxdepth: 1
:hidden:

environment-contract
devices
networks
../custom-environment
../custom-network-block
../how-to/add-device
../how-to/add-environment
../how-to/custom-hems
../how-to/add-network
```
