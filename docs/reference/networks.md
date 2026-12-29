# Networks and power-flow functions

Call `solve_pf` on a network directly or use the same model in an
environment. For AC networks the default `native_lu` solver uses native
JAX for both the forward solve and the implicit gradient.

[Standalone example](../how-to/solve-power-flow.md) ·
[Sparse equations and derivatives](../concepts/sparse-power-flow.md) ·
[Solver comparison](../reproducibility/power-flow-solvers.md)

Concrete network models are provisional. Implement `NetworkBlock` to
supply a new model to an environment.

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

SAGEflex holds the regulator taps and capacitor states fixed at the settings
OpenDSS obtained at 20% of the original load. Changing the load in SAGEflex
does not trigger further control actions. Ten weakly induced auxiliary
conductors remain in the solve but are excluded from nominal-voltage constraints.

To reproduce the saved IEEE 8500 reference solution, set
`feeder_base_load_scale=0.2` in SAGEflex (the standalone default is `1.0`).
In OpenDSS, follow the [export procedure](https://github.com/PSALOxford/SAGEflex/blob/main/tests/benchmarks/numerics/power_flow/import_ieee8500.py).

1. Compile `Master-unbal.dss`. Multiply each load's original kW and kvar
   by 0.2, including loads with `Status=Fixed`. Keep `LoadMult=1` because
   [fixed loads ignore the global multiplier](https://opendss.epri.com/Status.html).
2. Run `Set MaxIterations=100 MaxControlIter=100` and `Solve`. Wait for
   convergence and completion of all control actions. Then run
   `Set ControlMode=Off` to retain the same tap and capacitor settings.
3. Run `BatchEdit Load..* Vminpu=0.01 Vmaxpu=100` to keep the loads at
   constant P and Q over the voltage range of the reference case.
   Run `Set Tolerance=1e-10` and `Solve` again.

To reproduce an IEEE 8500 scenario from Case Study 2, start from this
20% operating point with the controls fixed. Each load has an independent
multiplier drawn uniformly from [0.8, 1.2], applied to both P and Q.
Use the same multipliers in both solvers.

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

For a `DistNetEnv` or `TransDistNetEnv` configuration, call
`sageflex.plot_network(config)` directly after `sageflex.load_config`.
The plot shows one meter per agent. It needs no dataset or training run.
For a standalone network, pass the network object:

```python
from sageflex.networks import DistributionNetwork
import sageflex

network = DistributionNetwork.create(
    network_name="ieee8500", num_meters=3, seed=42,
    feeder_base_load_scale=0.2,
    distribution_power_flow="implicit_zbus",
    distribution_linear_solver="native_lu",
)
axis = sageflex.plot_network(network, meter_types=["battery", "heat_pump", "gen"])
axis.figure.savefig("ieee8500.png", dpi=220, bbox_inches="tight")
```

`plot_network` draws all feeder buses and configured meters. Colors identify
primary phase; circles, squares and triangles identify batteries, heat pumps
and generators. IEEE8500 uses the GradMA bus-level layout with schematic LV
expansion. Existing rollout animations use these same case coordinates.
Static plots and animations share bus connections and resource placement;
the IEEE8500 resource shapes also match. Static colors identify primary phase.
Animation colors instead show recorded voltage, current loading and net power.

Download {download}`ieee8500.py <../examples/ieee8500.py>` and run it in
your [SAGEflex environment](../installation.md). Use the first command for
the JAX-native solver or the second for CUDA 13 with cuDSS.

```shell
python ieee8500.py --output ieee8500.png
python ieee8500.py --solver spineax_cudss --output ieee8500-gpu.png
```

The {download}`bundled model record <../../src/sageflex/networks/cases/ieee8500/README.md>`
and {download}`source checksums <../../src/sageflex/networks/cases/ieee8500/metadata.json>`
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
    distribution_linear_solver="native_lu",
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

Use the same script and solver choice for the three-copy network.

```shell
python ieee8500.py --network ieee8500_multi_3 --output ieee8500-multi.png
python ieee8500.py --network ieee8500_multi_3 --solver spineax_cudss --output ieee8500-multi-gpu.png
```

### Transmission imports

`TransmissionNetwork.from_ppc(case_dictionary, **solver_options)` accepts
MATPOWER/PYPOWER arrays. `from_pandapower(network, **solver_options)` converts
a balanced AC network on the host. The standard installation includes both packages.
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
| `slack_p_kW` | float32 scalar active power supplied by the slack in kW |
| `slack_q_kVAr` | float32 scalar reactive power supplied by the slack in kVAr |
| `status` | `SolverStatus`: bool convergence, float32 residual, int32 iteration count |
| `measurements` | Fixed-shape model-specific PyTree below |

Positive slack power supplies the modelled network. The copper plate sums
meter imports at the shared point of common coupling (PCC). Distribution
networks sum the slack phases, and standalone transmission networks sum
net injections at the slack buses. A coupled network reports the sum of
the **unscaled distribution imports**. Its transmission slack injection
is a separate quantity.

`initial_solver_state()` supplies the initial numerical state. Transmission
cuDSS returns factor storage that subsequent calls can reuse with the same
batch layout. Coupled models carry it in the transmission component.
Distribution and copper plate solves return `()`, as do native and CPU KLU
transmission solves. KLU caches numerical factors internally.

The default voltage start comes from the case. A standalone transmission
solve accepts explicit `initial_voltage_pu` and `initial_angle_rad` independently
of the factor state. The network object stays unchanged. A failed solve
returns its own measurements and convergence status.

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
available to `verify-data`; no profile lookup occurs in `solve_pf`.

For optional multi-device training, `to_device(device)` returns a network
replica at host construction. Pure-JAX blocks can return themselves. Built-in
cuDSS blocks create fresh device-local factors; dynamic NR factor state keeps
one common PyTree layout and is rebound to the owning device before each call.
No network equations or convergence tolerances change. See
{doc}`../how-to/add-network` for the custom-block contract and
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

The default is `native_lu` for forward power flow and implicit adjoints,
using the [precision of the selected JAX backend](../concepts/sparse-power-flow.md#hardware-and-precision). Distribution defaults to
`implicit_zbus`; transmission uses direct Newton solves. cuDSS and CPU KLU
remain explicit alternatives. Krylov methods are optional prototypes,
not the recommended performance path. The current paper's GMRES forward
comparison is slower than native direct in every fully converged pair.
Better preconditioning remains future work; no backward speedup follows
from that forward table. See {doc}`../reproducibility/power-flow-solvers`.

For batched CPU studies, consider the included `sparsax_klu` backend.
It supports the same checked first-order reverse derivative, without Python
host callbacks.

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
Y and solves for voltage at each step. For a stable final block of at most
96 unknowns, `native_lu` can cache its dense inverse and LU factors. If the
whole system fits in this block, the inverse is the full Z matrix.
`distribution_linear_solver` selects
`native_lu` (default, standard JAX), optional
`spineax_cudss` (NVIDIA CUDA 13), or `sparsax_klu` (CPU, installed with
SAGEflex), or the Krylov prototypes `native_gmres` and `native_bicgstab`.
The three direct solvers require `implicit_zbus`.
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

For restricted pivots or a cached inverse, the solver first bounds the error
in each complex equation. If the bound is inconclusive, it checks the
residual directly. A failed check triggers one correction and a second check
for that right-hand side. A member that still fails uses row pivoting on
the full physical matrix. Python and SciPy prepare the sparse
indices and orderings. Numerical factorization and substitution use JAX.

All three direct backends solve the **complete distribution adjoint matrix**.
At the converged voltage,
AD of the forward current equation gives local wye/delta derivative blocks:

```{math}
J_{\mathrm{KCL}}=Y_{\mathrm{R}}-C,\qquad
J_{\mathrm{KCL}}^\top\mu=g,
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
unchanged. Krylov adjoints have no strict posterior residual acceptance test.
These are approximate sensitivities for learning, not exact-root derivative
guarantees.

Set the following construction-time options on `DistributionNetwork.create`,
`TransmissionNetwork.create`, or the grid environment's `EnvironmentParameters`:

| Option | Type | Default | Meaning |
| --- | --- | --- | --- |
| `native_adjoint_tolerance` | float | `1e-2` | Dimensionless relative tolerance of the Krylov backward linear solve. |
| `native_adjoint_regularization` | float | `1e-5` | Diagonal term `alpha`, in the chosen residual Jacobian's scale; `0.0` disables it. |

```python
from sageflex.networks import DistributionNetwork

network = DistributionNetwork.create(
    distribution_linear_solver="native_gmres",  # Explicit Krylov comparison.
    native_adjoint_tolerance=1e-4,
    native_adjoint_regularization=1e-6,
)
power_flow = network.solve_pf()
```

The same two keyword arguments work in both grid `EnvironmentParameters`
classes. A `TransDistNetEnv` applies them to its transmission and distribution
Krylov adjoints. Independently constructed networks can use different settings.
These options do not affect forward PF, direct solvers or unrolled derivatives.
Changing them rebuilds the bound native backward computation; it does not
change the number of observations, actions or environment states.

Every implicit backend replaces NaN and positive/negative Inf adjoint
components with zero before parameter backpropagation. Finite components stay
unchanged. Non-finite roots or output cotangents and failed forward solves
remain invalid. This rule is fixed; it has no configuration switch. Clearing
components can remove part of a network's gradient, so a finite result does
not prove sensitivity accuracy.

Neither direct nor Krylov adjoints use a posterior residual rejection gate.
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
matters. Check convergence and sensitivity accuracy over the operating
range of your study.

Transmission Newton--Raphson defaults to `transmission_linear_solver="native_lu"`.
This sparse direct solver uses the same standard JAX operations on CPU and
accelerators with FP64 support. It groups the free coordinates of each bus
and first tries to eliminate independent buses with few neighbours. If a
level eliminates few unknowns after many updates, the planner can use
METIS to reorder the original graph. PyMetis is installed by default on
Linux x86-64 and macOS. Other platforms can use the `metis` extra.
Without PyMetis the planner keeps the greedy ordering.

The greedy order supports global updates or multifrontal assembly. METIS
uses multifrontal assembly. The batch size can affect how many levels to
eliminate and how to group the blocks. At the default start, the first
Jacobian is independent of the injections. With a positive iteration limit
the solver can reuse its factors or the response to a new mismatch.
Supplying either initial voltage magnitude or angle bypasses this reuse.
Later steps use the Jacobian at the current voltage.

A componentwise backward-error check after sparse elimination detects members
that need a pivot outside the local block. Sparse LU solves that member's
linear system with wider row pivots at the same voltage. The shared Newton
loop then applies damping and counts one update. The transpose solve uses the
Jacobian at the converged root. The solver returns empty factor state.
Pass bus-ordered `initial_voltage_pu` and `initial_angle_rad` to `solve_pf` to
start each member from its own PQ magnitudes and non-slack angles. Each omitted
component uses the case start. Slack voltage and PV magnitudes use case setpoints.

The optional `spineax_cudss` backend uses persistent numeric factors and one
exact block solve under an environment `vmap`; its Jacobian values are formed
directly on the fixed Ybus-derived sparse pattern rather than through a dense
per-environment matrix. It is available only through the optional CUDA 13
installation. Every solver follows the same residual-controlled
`jax.lax.while_loop`, stopping at convergence or
`transmission_max_iterations` (default 100), and exposes only the checked converged-root
implicit derivative. Solver status reports the actual Newton-update count.
For timing and memory trade-offs, see the
[power flow benchmarks](../reproducibility/power-flow-solvers.md).
The older comparisons against dense Z and GMRES do not measure
the current native direct solver.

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
{doc}`../reproducibility/power-flow-solvers` for the benchmark scope.
Report the named case, derivative mode, tolerances, source commit, and
residuals with any result.

See {doc}`../how-to/add-network` for the network interface and how to
declare network profiles separately from agent and device profiles.

## Callable reference

Construction runs on the host. `solve_pf` compiles automatically and accepts
numerical arrays without an RL environment or dataset. See
{doc}`../tutorials/5_standalone_power_flow` for inputs, outputs, gradients and timings.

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
