# Networks and power-flow functions

Use {doc}`../how-to/solve-power-flow` for an executable standalone example.
The same physical models and `solve_pf` methods run inside environments.
Concrete network models are provisional; the small `NetworkBlock` contract
is the environment extension boundary.

## Solver inputs

| Model | Call | Input meaning |
| --- | --- | --- |
| Copper plate | `solve_pf(p_kW, q_kVAr)` | float32 (A,) meter consumption, kW/kVAr |
| Distribution | `solve_pf(p_kW=None, q_kVAr=None, *, fixed_demand_scale=None, wye_load_kVA=None, delta_load_kVA=None, solver_state=None)` | optional float32 (A,) meter consumption; optional physical case load arrays |
| Transmission | `solve_pf(p_inj_pu=None, q_inj_pu=None, *, initial_voltage_pu=None, initial_angle_rad=None, solver_state=None, max_iterations=100, convergence_tolerance=1e-5, adjoint_diagnostic=None)` | float64 (N_bus,) net generation minus consumption, pu on `base_mva`. Optional bus-voltage starts use pu and radians. |
| Transmission-distribution | `solve_pf(p_kW=None, q_kVAr=None, *, solver_state=None, fixed_demand_scale=None, transmission_demand_scale=None)` | float32 (A,) feeder meter consumption and dimensionless fixed-load scales |

`A` counts physical meter ports, not devices. Standalone distribution models
default to zero meters and the full case loads
(`feeder_base_load_scale=1.0`). Built-in environments still pass their
configured meter count and base-load scale explicitly. There is no episode
length or profile dictionary in the numerical interface.

Distribution load replacement arrays are complex (N_phase,) kVA. They exclude
the slack bus and follow case bus row order: A/B/C for wye and AB/BC/CA for
delta. Each replacement overrides that connection's scaled case loads;
meter loads are added afterwards. Omitted meter components are zero.
`fixed_demand_scale` defaults to ones and follows
`feeder.fixed_demand_indices`; coupled models concatenate those rows in feeder
order. `transmission_demand_scale` follows
`transmission.fixed_demand_indices`. These arrays need no dataset provider.

`TransmissionNetwork.create(case_name="case14")` keeps the original slack,
PV, and PQ types. `specified_power(fixed_demand_scale=None)` returns the case
P/Q vectors for editing. `bus_ids` holds external bus IDs; all solve vectors
use row indices. Only non-slack P and PQ Q are specified; slack P/Q and PV Q
are solved quantities. The stopping tolerance is the maximum pu mismatch.
An explicit `connection_bus` enables the existing PV feeder embedding.

`DistributionNetwork.available_networks()` discovers the complete bundled
CSV feeder exports, plus the maintained IEEE13/IEEE123/IEEE8500/reduced-EULV models.
It excludes auxiliary tables and repeated raw DSS variants. Voltage pu uses
the nominal base at each bus, not a single feeder-wide base.

(networks-ieee8500)=
### IEEE8500

`network_name="ieee8500"` loads the GradMA model: 4,876 buses, 8,541 conductor
nodes including the three source conductors, and 2,354 constant-PQ loads.
Its 8,538 non-slack voltages use the original conductor order, without ABC
padding. `feeder.phase_bus_indices` maps these rows to bus-table rows;
`feeder.phase_ids` identifies upstream primary A/B/C as 0/1/2. Secondary
legs retain their actual electrical identity and inherit the service
transformer's primary phase only for phase-group reporting.

The exported regulator taps and capacitors were settled at 20% native load
and then fixed. The default standalone scale is still 1.0; select 0.2 to
compare with the saved OpenDSS reference. Controls do not run again when
injections change. Ten weakly induced auxiliary conductors remain in the
solve but are excluded from nominal-voltage constraints.

The 20%-load point passed CPU KLU and GPU cuDSS checks. At full native load,
the frozen-control case did not converge within 200 iterations in the CPU KLU
check. This is a solver outcome, not proof that the operating point is
physically infeasible. SAGEflex does not change load scale or controls to
make the solve appear successful.

With `implicit_zbus`, `native_lu` uses sparse JAX factors. Other sparse
direct options include `sparsax_klu` on CPU and `spineax_cudss` on CUDA 13.
`explicit_zbus` builds the roughly 1.17 GB dense complex128 inverse on the
host and supports implicit and 20-step unrolled derivatives. This
model starts from its no-load voltage and allows at most 200 fixed-point
iterations, as in GradMA. Its status residual is the maximum of the pu
voltage change and row-wise relative KCL residual, both with tolerance 1e-8.
The implicit derivative uses the converged Z-bus root. The iterative native
adjoints use the approximate policy described below. Native LU solves the
complete physical KCL adjoint. The implicit differentiation boundary checks
forward convergence and finite values.

Use a sparse direct solver for this case. In bounded local probes at the
reference load, native sparse-Y BiCGSTAB did not converge and native sparse-Y
GMRES did not finish within its wall-time budget. These outcomes are retained;
they are not successful solves or a measured speed comparison. The dense-Z
paths passed the checked implicit and unrolled gradient probes with both
native adjoint choices.

Meter and replacement inputs remain kW/kVAr and kVA. Only wye ports are
available for this model; `delta_load_kVA` is not supported. Reported line
currents include line/reactor from-end primitive-admittance currents, with
zero entries for absent conductors. They are diagnostics, not enforced limits.
For a `DistNetEnv`, set `capacity_scale` explicitly for the intended fleet;
there is no automatic IEEE8500 fleet-size calibration.

Plot the network without an environment or power-flow solve:

```python
from sageflex.networks import DistributionNetwork
from sageflex.viz_tools import plot_network

network = DistributionNetwork.create(
    network_name="ieee8500", num_meters=3, seed=42,
    feeder_base_load_scale=0.2,
    distribution_power_flow="implicit_zbus",
    distribution_linear_solver="sparsax_klu",  # CPU
)
power_flow = network.solve_pf()
axis = plot_network(network, meter_types=["battery", "heat_pump", "gen"])
axis.figure.savefig("ieee8500.png", dpi=220, bbox_inches="tight")
```

`plot_network` draws all feeder buses and configured meters. Colors identify
primary phase; circles, squares and triangles identify batteries, heat pumps
and generators. IEEE8500 uses the GradMA bus-level layout with schematic LV
expansion. Existing rollout animations use these same case coordinates.
Static plots and animations share bus connections and resource placement;
the IEEE8500 resource shapes also match. Static colors identify primary phase.
Animation colors instead show recorded voltage, current loading and net power.

Run the complete example with either explicit solver choice:

```shell
JAX_PLATFORMS=cpu uv run python docs/examples/ieee8500.py --output /tmp/ieee8500.png
CUDA_VISIBLE_DEVICES=0 uv run python docs/examples/ieee8500.py --solver spineax_cudss --output /tmp/ieee8500-gpu.png
```

The {download}`bundled model record <../../src/sageflex/data/networks/ieee8500/README.md>`
and {download}`source checksums <../../src/sageflex/data/networks/ieee8500/metadata.json>`
describe the import. Runtime loading does not require OpenDSS or the GradMA
repository.

### Coupled IEEE8500 copies

`network_name="ieee8500_multi_3"` joins three IEEE8500 copies at the
three-phase `HVMV_Sub_HSB` HV bus. There is one `SourceBus` slack and one
source-to-HV series reactor. Each copy retains its own HV/MV transformer,
regulators, capacitors, lines and loads. This is one coupled AC solve, not
independent feeder solves followed by power summation.

The positive integer suffix sets the copy count N. The common reactor always
uses its original impedance divided by N; there is no separate count or
impedance setting. Downstream equipment is unchanged. All copies share the
solved HV voltage, so changing one feeder's demand affects the others.
Controls remain frozen at the original single-feeder 20%-load setting.

```python
network = DistributionNetwork.create(
    network_name="ieee8500_multi_3",  # three copies, source impedance Z/3
    feeder_base_load_scale=0.2,
    distribution_power_flow="implicit_zbus",
    distribution_linear_solver="sparsax_klu",  # spineax_cudss on CUDA 13
)
power_flow = network.solve_pf()
```

There are `2 + 4874*N` buses, `6 + 8535*N` conductor nodes including slack,
and `2354*N` fixed-load profile targets. `ieee8500_multi_1` preserves IEEE8500's
node order and solution. For N>1, non-slack rows begin with the three common
HV conductors, followed by each feeder's private conductors in original order.
Copied names use `feeder_0:`, `feeder_1:`, etc. Find a meter's non-slack row
in `network.feeder.pf_model.case["node_names"][3:]`; do not assume ABC padding.
The static plot and rollout animation reuse the original within-feeder layout,
tiled around one common source/HV connection.

Use the same `network_name` in `DistNetEnv`, `TransDistNetEnv`, or each
`DistributionFeeder`. Different names such as `ieee8500_multi_2` and
`ieee8500_multi_3` can coexist in a coupled transmission model.
Set `capacity_scale` explicitly as for single IEEE8500. Profile declarations
and network construction use the same copied load indices.

For custom device placement, `sageflex.networks.ieee8500.feeder_node_maps`
maps the original IEEE8500 conductor names to each copy. Call
`maps = feeder_node_maps(node_names, num_feeders)` with the original names,
including the three slack conductors. The returned NumPy integer array has
shape `(num_feeders, len(node_names))`. A non-slack meter index `i` maps to
`maps[f, i + 3] - 3` on feeder `f`. The source and HV indices are shared;
downstream indices are separate. This build-time function does not construct
a power-flow solver.

The same sparse/direct and derivative options apply. Prefer sparse Y: dense
Z storage grows quadratically with N. Large injections may cause
non-convergence; check `power_flow.status`.
These settings do not guarantee feasibility or convergence.
`available_networks()` lists bundled cases, not every integer-suffix variant.

Generate a three-feeder drawing and solve on CPU or GPU:

```shell
JAX_PLATFORMS=cpu uv run python docs/examples/ieee8500.py --network ieee8500_multi_3 --output /tmp/ieee8500-multi.png
CUDA_VISIBLE_DEVICES=0 uv run python docs/examples/ieee8500.py --network ieee8500_multi_3 --solver spineax_cudss --output /tmp/ieee8500-multi-gpu.png
```

### Transmission imports

`TransmissionNetwork.from_ppc(case_dictionary, **solver_options)` accepts
MATPOWER/PYPOWER arrays. `from_pandapower(network, **solver_options)` converts
a balanced AC network on the host using the optional `power-flow` extra.
Named `create(case_name=...)` calls accept pandapower network factories in
addition to the four original case sources. No pandapower call occurs inside
`solve_pf`, `jit`, or `vmap`.

The import retains fixed PQ/PV/slack equations, line charging and conductance,
asymmetric branch impedance, taps, phase shifts and shunts. Active ZIP, FACTS
and AC/DC elements are outside this model and raise `NotImplementedError`.
Controller execution, Q-limit switching, OPF, and topology derivatives are
not part of this interface. Conversion preserves the physical equations;
it does not guarantee convergence from a flat start within the iteration budget.

For pandapower inputs, `source_bus_ids` contains original bus indices and
`source_bus_rows` maps them to solve-vector rows (`-1` for inactive buses;
duplicate rows for fused buses). Converted `bus_ids` need not equal source
bus indices. All topology and conversion choices are build-time values.

`TransmissionDistributionNetwork.create(distributions=(...), transmission=...)`
composes existing physical models. Its optional `meter_indices` gathers each
feeder's ports from the global P/Q vectors; the default is consecutive ports.
Feeders with the same static solver object and exact leaf layout run in
batches. Reuse a base distribution model and replace its numeric leaves when
sharing geometry. Independently constructed solvers remain separate groups;
composition never substitutes another model based on a case-name match.
The solve then sends scaled active feeder imports into the transmission NR
solve. It remains one-way coupling, not a two-way T&D iteration.

## Results and numerical state

Built-in `solve_pf` methods use JAX's native JIT decorator. Ordinary calls
compile automatically, while the network's numerical arrays remain PyTree
leaves for batching and differentiation. Transmission `max_iterations` and
`convergence_tolerance` are static arguments; changing them can recompile.
Use `with jax.disable_jit():` for eager debugging. An outer training JIT,
`vmap`, and reverse-mode gradients still compose with the same equations.

Every model returns `PowerFlowOutput`:

| Field | Meaning |
| --- | --- |
| `solver_state` | Persistent numerical PyTree, not RL state; stateless models return `()` |
| `substation_p_kW` | float32 scalar active import; transmission reports solved slack generation, coupled models sum feeder imports before coupling scales |
| `substation_q_kVAr` | float32 scalar reactive import in the same boundary convention |
| `status` | `SolverStatus`: bool convergence, float32 residual, int32 iteration count |
| `measurements` | Fixed-shape model-specific PyTree below |

`initial_solver_state()` supplies persistent factor state. All `solve_pf`
calls accept `solver_state`; Z-bus and copper plate do not use it. Native NR
and CPU KLU also return `()`. KLU reuses an internal content-keyed numeric
cache; no issued factor token enters the numerical state. The cuDSS path
returns reusable numerical factors, not
previous voltage guesses. Every voltage solve starts from its case settings.
The network object is never mutated. Failure remains visible and
never substitutes stale successful physics.

For cuDSS transmission, ordinary forward calls prepare only the factors used
by Newton iterations. Reverse-mode differentiation also prepares the final
Jacobian and its transpose for the implicit gradient. This happens
automatically; it needs no configuration change. Returned numerical state is
reusable across forward and gradient calls of the same batch layout.

| Measurements | Fields |
| --- | --- |
| Copper plate | Empty PyTree: no bus or line state |
| Distribution | `bus_voltage_pu` (N_phase,), excluding slack; `line_current_A` (N_line,3); `meter_voltage_pu` (A,) |
| Transmission | `bus_voltage_pu` (N_bus,), `bus_angle_rad` (N_bus,), `line_flow_MVA` (N_line,), optional `line_current_A` (N_line,2) |
| Coupled | Distribution/transmission measurements, separate status for each layer and feeder, `feeder_p_kW` (F,) before transmission scaling |

All listed measurements are float32 magnitudes except angles (rad).
Transmission line flow is the larger apparent power at the two branch ends.
Two-ended currents are reported only if every branch-end base kV is available.
Distribution absent phases remain in case array order; use
`feeder.energised_phase_indices` when reducing voltages.
Coupled residual is the maximum layer residual, not a single physical unit:
Z-bus reports its voltage/current iteration residual; NR reports pu mismatch.

## Environment extension boundary

An injected `NetworkBlock` supplies `solve_pf`, `initial_solver_state`,
`meter_to_bus`, `profile_requirements`, `injection_component_abs_limit`,
and construction-only `numeric_bounds`. An environment maps current profile
leaves to physical solver arguments in its own `network_step`, then builds
state, observations, constraints, and rewards. Network-owned schemas remain
available to `init-data`; no profile lookup occurs in `solve_pf`.

For optional multi-device training, `to_device(device)` returns a network
replica at host construction. Pure-JAX blocks can return themselves. Built-in
cuDSS blocks create fresh device-local factors; dynamic NR factor state keeps
one common PyTree layout and is rebound to the owning device before each call.
No network equations or convergence tolerances change. See
{doc}`../custom-network-block` for the custom-block contract and
{doc}`../training` for the experimental hardware scope.

SpineAX's `SPINEAX_FACTOR_CACHE` is process-wide and defaults to eight factor
contexts. A sparse-Y feeder retains its forward factor per device; compact
IEEE8500 also retains a transpose factor for the fixed-point RHS pullback.
Each reverse call factors the complete operating-point Jacobian. Long reverse
scans, multiple devices, coupled NR and distinct feeders can evict factors and
cause rebuilding. A setting such as `SPINEAX_FACTOR_CACHE=32` retains more
contexts, but also more memory; measure both at the intended batch and horizon.
This is an explicit experiment setting, not an automatically selected solver
or a measured scaling claim.

Distribution meter placement uses the case's actual phase connections: a wye
slot needs its single phase, while a delta slot needs both phases of AB, BC or
CA. Explicit `net_index` values and random placement use the same valid slots.

Copper-plate arithmetic is float32 throughout. Distribution and
transmission-distribution declare float64/complex128 internal solver precision
and require process-wide JAX x64 when constructed; importing their solver
modules alone does not change precision. The training header and run artifact
record this distinction.

`NetworkNumericPrecision` is optional metadata for a custom block. When it is
absent, the run artifact records the solver precision as undeclared instead of
guessing it.

```{tip}
**For transmission Newton--Raphson on a compatible Linux/NVIDIA CUDA 13
machine, start with `transmission_linear_solver="spineax_cudss"`.** The retained
RTX PRO 5000 campaign measured a 6.00x--8.04x forward speed-up across case14,
case30, case118, and case300 workloads. Valid gradient comparisons improved by
7.39x--52.76x; at the measured case300 points, the native adjoint failed the
historical residual gate while the cuDSS adjoint remained finite. That gate
is no longer used in the current implementation. Use the portable native
solver on CPU, TPU, CUDA 12, or unsupported NVIDIA hardware, and check cuDSS
factor memory at the intended parallel batch size. See
{doc}`../reproducibility/power-flow-solvers` for the complete tables and
protocol.
```

The current all-options matrix in
{doc}`../reproducibility/network-coverage` includes native BiCGSTAB, CPU checks,
unrolled derivatives and failure records. BiCGSTAB can be faster than cuDSS
for forward-only transmission solves on some cases. Native sparse-Y and
case300 adjoints also have recorded failures; choose the solver for the
intended case, batch and derivative objective.

For batched CPU studies, consider the included `sparsax_klu` backend.
It supports the same checked first-order reverse derivative, without Python
host callbacks. Small single-point solves can favor other implementations;
see the CPU comparison in {doc}`../reproducibility/network-coverage`.

The copper plate's capacity constraint belongs to `HEMS`, not to the block.
Likewise, voltage and line-flow limits are interpreted by the environment. A
network reports physics and status; the research task decides which outputs
become observations or constraints.

Injected coupled networks may use different voltage bands and line-current
reference limits within one exact-size feeder batch. These limits are numeric
PyTree leaves; topology and solver choices remain static. The distribution
current reference still does not activate a built-in current constraint.

Distribution experiments use one Z-bus equation with two representations:
`explicit_zbus` stores the dense inverse, while `implicit_zbus` retains sparse
Y and performs a linear solve at each fixed-point step. The latter does not
retain dense Z after construction. `distribution_linear_solver` selects
`native_gmres`, `native_bicgstab`, `native_lu` (standard JAX), optional
`spineax_cudss` (NVIDIA CUDA 13), or `sparsax_klu` (CPU, installed with
SAGEflex). The three direct solvers require `implicit_zbus`.
`sparsax_klu` is also available for transmission NR through
`transmission_linear_solver`; explicitly select `JAX_PLATFORMS=cpu`.
No device selection or solver fallback is automatic.
See {doc}`../how-to/solve-power-flow` for an executable CPU example.

For ABC-slot models, both Z-bus representations use the existing fixed
`Y + 1e-20 I` matrix. IEEE8500 retains its exported compact admittance without
adding absent-phase slots or this diagonal regularization.
In sparse Y this keeps absent-phase coordinates, which would otherwise give
empty rows. The earlier sparse-Y path used unregularized Y. The active
coefficients are unchanged in float64 for the tested missing-phase models;
this is not an adaptive regularization or support for arbitrary islands.
KLU solves complex forward Y through its equivalent sparse real block matrix.
`native_lu` partitions the conductor graph at construction. JAX factors
the fixed admittance and reuses the factors across right-hand sides. When
removing junctions exposes components with identical coefficients and identical
couplings in both directions, the solver computes the junction voltages from
their normalized mean load. It then solves each component with its own load.
Other components keep their own coefficients. Changes to line parameters,
taps or shunts require rebuilding the factors.

For small interior blocks, JAX selects the substitution operation when it
traces a solve. The choice uses the block dimensions and the number of
independent right-hand sides across mapped batch axes. A small workload uses
an elementwise product and reduction. A larger workload uses matrix
multiplication with the same factors. Each environment supplies its own load
and voltage iterate.

The default partition targets 32 interior conductors. During substitution a
stage with more than 32 domains connected to the separator uses matrix
multiplication. For smaller stages, a grouped factor with up to 8,192
entries can use a reduction if the total number of entries in the stage's
inverse and transfer factors times the mapped batch width is at most
1,572,864. These empirical cutoffs govern execution time. The selected
operation uses the same complex factors and the same physical row check.
The crossover in elapsed time can vary with the device and factor shapes.

The forward and ordinary transpose solves check reconstructed voltages against
each original complex equation. A failed check triggers one residual correction
and a second check for that right-hand side. A member that still fails uses
row pivoting on the full physical matrix. Python and SciPy prepare the sparse
indices and orderings. Numerical factorization and substitution use JAX.

All three direct backends solve the **complete distribution adjoint matrix**.
At the converged voltage,
AD of the forward current equation gives local wye/delta derivative blocks:

```{math}
J_{\mathrm{KCL}}=Y_{\mathbb R}-C,\qquad
J_{\mathrm{KCL}}^{\mathsf T}\mu=g,
```

where `C` is the real load-current Jacobian and `g` is the voltage cotangent.
ABC-slot models and compact native LU use the physical KCL residual directly.
Compact KLU and cuDSS express the same derivative in fixed-point coordinates
as `lambda = g + C.T @ mu`. This form avoids cancellation in `Y_real.T @ mu`.

Native LU finds independent conductor domains coupled through a small set of
junctions in the admittance graph. Domains with the same directed sparsity
share symbolic indices. Each domain uses its own admittance coefficients,
load derivatives and right-hand side. JAX factors the interior Jacobian once
and solves for its right-hand side and the columns coupling it to the
junction adjoints. A dense Schur complement gives the junction adjoints.
Each tile gathers its own local
currents and right-hand sides from the physical arrays. This bounds temporary
storage while keeping each interior factorization available for all port
right-hand sides. The solver checks every original
equation, refines an inaccurate solution and uses full row pivoting when
needed. Other topologies use the sparse bus-block LU and its row-pivot check.
KLU and the bus-block path apply one linear residual correction. cuDSS uses
its sparse numerical refactorization at each operating point. The reverse
rule assembles the operating-point Jacobian on demand. Ordinary forward
calls use the fixed-admittance solver. The compact feeder prepares sparse row
coordinates at construction for KCL residuals and line-current measurements.

The cuDSS cache holds the latest numerical factor ID and batch size in a
two-integer JAX Ref, outside physical state and checkpoints. A batch-layout
change starts a new analysis. Stable-layout repeated gradients and reverse
scans reuse symbolic resources, not old matrix coefficients or solutions.
SpineAX cache eviction can still require rebuilding. Time compilation, first
analysis and steady-state public derivatives separately; a backward-kernel
timing does not include PF, output construction or the scalar objective.

Sparse-Y convergence additionally checks the
final KCL current residual, so a finite but inaccurate inner solve cannot be
accepted merely because two fixed-point iterates stopped changing.

Solver applicability is explicit: `implicit_zbus` requires the `implicit`
derivative and uses the selected solver for each sparse-Y forward solve and its
adjoint;
`explicit_zbus + implicit` uses it only for the adjoint; and
`explicit_zbus + unrolled` performs dense Z multiplications without an
iterative linear solve, so the solver field is recorded but does not affect
that path.

`distribution_derivative` selects `implicit` or `unrolled` within those
applicability rules. The implicit derivative solves the converged residual
adjoint. The unrolled option executes and differentiates the original dense-Z
fixed trace of at most 20 Z-bus iterations, and reports the residual and
iteration count from that trace. Sparse-Y unrolled is rejected during
construction. The fixed trace is numerical comparison evidence rather than a
global guarantee about root sensitivity.

All native GMRES and BiCGSTAB implicit adjoints solve
`(J.T + alpha I) adjoint = cotangent`. The default relative tolerance is
`1e-2`, the default `alpha` is `1e-5`, and absolute tolerance stays zero.
This applies to both distribution representations,
IEEE8500, and transmission Newton--Raphson. `J` is the Jacobian of that path's
real-coordinate residual. Existing iteration limits and GMRES restarts remain
unchanged. Native adjoints have no strict posterior residual acceptance test.
These are approximate sensitivities for learning, not exact-root derivative
guarantees.

Set the following construction-time options on `DistributionNetwork.create`,
`TransmissionNetwork.create`, or the grid environment's `EnvironmentParameters`:

| Option | Type | Default | Meaning |
| --- | --- | --- | --- |
| `native_adjoint_tolerance` | float | `1e-2` | Dimensionless relative tolerance of the native backward linear solve. |
| `native_adjoint_regularization` | float | `1e-5` | Diagonal term `alpha`, in the chosen residual Jacobian's scale; `0.0` disables it. |

```python
from sageflex.networks import DistributionNetwork

network = DistributionNetwork.create(
    native_adjoint_tolerance=1e-4,
    native_adjoint_regularization=1e-6,
)
power_flow = network.solve_pf()
```

The same two keyword arguments work in both grid `EnvironmentParameters`
classes. A `TransDistNetEnv` applies them to its transmission and distribution
native adjoints. Independently constructed networks can use different settings.
These options do not affect forward PF, direct solvers or unrolled derivatives.
Changing them rebuilds the bound native backward computation; it does not
change the number of observations, actions or environment states.

Every implicit backend replaces NaN and positive/negative Inf adjoint
components with zero before parameter backpropagation. Finite components stay
unchanged. Non-finite roots or output cotangents and failed forward solves
remain invalid. This rule is fixed; it has no configuration switch. Clearing
components can remove part of a network's gradient, so a finite result does
not prove sensitivity accuracy.

Neither direct nor native adjoints use a posterior residual rejection gate.
Finite cleaned adjoints are accepted when the forward solve converged and
the root and output cotangent are finite. This does not certify derivative
accuracy for an ill-conditioned system. CPU KLU's one complete-system residual
correction remains part of the linear solve, not an acceptance threshold.

`PowerFlowOutput.status` reports forward `converged`, `residual` and
`iterations`; it is not a backward-solver report. GradMA/GradMAP report
`invalid_environment_gradient_fraction`: the fraction of active environment
rollouts with any raw NaN/Inf adjoint component before clearing. Multiple
components, steps or feeder solves count once per rollout. The warning says
components were cleared and gradients may be inaccurate, not that all learning
was rejected. Final finite contributions remain usable.

`rejected_environment_gradient_fraction` separately reports rollouts excluded
from learning because forward solves failed or final action gradients were
non-finite. Raw adjoint anomalies alone do not exclude a rollout. Neither
metric distinguishes NaN from Inf or measures the fraction of bad components.

The optional `adjoint_diagnostic` argument to network `solve_pf` is a zero
float32 scalar. It does not enter physical equations or solver state. A
first-order VJP returns a nonnegative diagnostic cotangent when an adjoint
contains nonfinite components. The learner differentiates a separate `(B,)`
probe, sums this signal across active steps and network levels, and uses `>0`
for the per-rollout report. This cotangent is a diagnostic channel, not the
physical derivative of an unused input or a higher-order sensitivity contract.
Forward power-flow equations, forward linear solves, stopping rules, and
unrolled differentiation stay unchanged. Direct distribution adjoints use
the complete sparse system described above.
Use a sparse direct solver or the unrolled comparison when sensitivity accuracy
matters. Historical physical-action gradient evidence applies to its recorded
source version, not automatically to the current approximate native policy. Its
scope, tolerances, non-smooth operations, and excluded outputs are recorded in
{doc}`../architecture/certifications/distnet-implicit-action-v1`. Selecting
`unrolled` and custom JAX networks are not blocked by a signature; they need
their own convergence checks and evidence for the study's operating domain.
The coupled case14 path has separate evidence at
{doc}`../architecture/certifications/trans-distnet-implicit-action-v1`.

Transmission Newton--Raphson also supports `transmission_linear_solver="native_lu"`.
This sparse direct solver uses the same standard JAX operations on CPU and
accelerators with FP64 support. It groups the free coordinates of each bus and
precomputes a low-degree elimination schedule from the case connectivity.
Each Newton update assembles its own numerical Jacobian. Independent bus
blocks form a Schur complement, followed by a pivoted dense solve. A
componentwise backward-error check after bus elimination detects members
that need a pivot outside the local block. Sparse LU solves that member's
linear system with wider row pivots at the same voltage. The shared Newton
loop then applies damping and counts one update. The transpose solve uses the
Jacobian at the converged root. The solver returns empty factor state.
Pass bus-ordered `initial_voltage_pu` and `initial_angle_rad` to `solve_pf` to
start each member from its own PQ magnitudes and non-slack angles. Each omitted
component uses the case start. Slack voltage and PV magnitudes use case setpoints.

The default `native_gmres` is portable across JAX CPU and
accelerator backends. `spineax_cudss` uses persistent numeric factors and one
exact block solve under an environment `vmap`; its Jacobian values are formed
directly on the fixed Ybus-derived sparse pattern rather than through a dense
per-environment matrix. It is available only through the optional CUDA 13
installation. Every solver follows the same residual-controlled
`jax.lax.while_loop`, stopping at convergence or
`transmission_max_iterations` (default 100), and exposes only the checked converged-root
implicit derivative. Solver status reports the actual Newton-update count.
The measured recommendation and its memory trade-off are documented in the
{doc}`../reproducibility/power-flow-solvers`.

On an RTX PRO 5000 Blackwell, the retained B=300 campaign measured sparse-Y
cuDSS forward/gradient speed-ups of 1.54x/1.45x on EULV and 1.39x/1.41x on
IEEE123, while IEEE13 remained faster with the dense default. Sparse Y reduced
the stored solve matrix by 34x and 56x on EULV and IEEE123, but total process
GPU memory was higher because cuDSS and its factors are additional runtime
state. For transmission, state-carrying cuDSS was faster for every measured
forward solve and every comparison with two valid gradients: case14 at B=300
took 1.42 ms per forward solve versus 8.51 ms with native GMRES, while the
largest case300 B=300 forward measurement took 9.01 ms versus 54.11 ms. The
case300 native GMRES forward solve converged but its implicit adjoint failed
the historical residual gate, so no gradient speed-up is claimed there; cuDSS produced a finite
adjoint for the measured points. These are conditional measurements, not
universal solver guarantees; use the linked raw results for the factor-state
protocol, exact batch memory cost, and complete timings.

## Model provenance and validation

The three-phase network implementation descends from the Apache-2.0
[OPLEM network model](https://github.com/PSALOxford/OPLEM/blob/main/src/oplem/Network_3ph_pf.py),
and its built-in 13-node data follow the
[IEEE PES radial test-feeder description](https://cmte.ieee.org/pes-testfeeders/wp-content/uploads/sites/167/2017/08/testfeeders.pdf).
The transmission `case14` arrays follow the
[MATPOWER IEEE 14-bus case](https://matpower.org/docs/ref/matpower4.1/case14.html).
These sources establish test-case provenance; they do not certify SAGEflex for
operational planning or prove agreement for arbitrary injections.

Focused executable checks cover eager/JIT consistency, solver status and
failure propagation, typed measurements, bounds, coupled-environment
semantics, and implicit/unrolled/finite-difference gradients on the maintained
feeders. Separate standalone benchmarks compare fixed-PQ equations with an
admittance-equivalent OpenDSS circuit and pandapower's Numba NR solver.
They are not validation of every original equipment/controller model or a
proof of global convergence. See
{doc}`../reproducibility/network-coverage` for scope and raw records.
Report the named case, derivative mode, tolerances, source commit, and
residuals with any result.

Follow {doc}`../how-to/add-network` for a minimal implementation. Network-owned
profiles are distinct from agent/device profiles and must be declared by the
block or environment build contract.

## Callable reference

Construction runs on the host. `solve_pf` compiles automatically and accepts
numerical arrays without an RL environment or dataset. Tutorial 13 provides
executed distribution and transmission examples, gradients and timing records.

```{eval-rst}
.. autoclass:: sageflex.networks.DistributionNetwork
   :members: available_networks, create, solve_pf, initial_solver_state

.. autoclass:: sageflex.networks.TransmissionNetwork
   :members: create, from_ppc, from_pandapower, specified_power, solve_pf, initial_solver_state

.. autoclass:: sageflex.networks.TransmissionDistributionNetwork
   :members: create, solve_pf, initial_solver_state

.. autoclass:: sageflex.networks.PowerFlowOutput

.. autofunction:: sageflex.viz_tools.plot_network
```
