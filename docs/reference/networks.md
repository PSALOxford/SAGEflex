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
| Transmission | `solve_pf(p_inj_pu=None, q_inj_pu=None, *, solver_state=None, max_iterations=100, convergence_tolerance=1e-5)` | float64 (N_bus,) net generation minus consumption, pu on `base_mva` |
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
CSV feeder exports, plus the maintained IEEE13/IEEE123/reduced-EULV models.
It excludes auxiliary tables and repeated raw DSS variants. Voltage pu uses
the nominal base at each bus, not a single feeder-wide base.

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
7.39x--52.76x; at the measured case300 points, the native adjoint failed its
residual check while the cuDSS adjoint remained finite. Use the portable native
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
`native_gmres`, `native_bicgstab`, optional `spineax_cudss` (NVIDIA CUDA 13),
or `sparsax_klu` (CPU, installed with SAGEflex). Both direct choices require `implicit_zbus`.
`sparsax_klu` is also available for transmission NR through
`transmission_linear_solver`; explicitly select `JAX_PLATFORMS=cpu`.
No device selection or solver fallback is automatic.
See {doc}`../how-to/solve-power-flow` for an executable CPU example.

Both Z-bus representations use the existing fixed `Y + 1e-20 I` matrix.
In sparse Y this keeps absent-phase coordinates, which would otherwise give
empty rows. The earlier sparse-Y path used unregularized Y. The active
coefficients are unchanged in float64 for the tested missing-phase models;
this is not an adaptive regularization or support for arbitrary islands.
KLU solves complex Y through its equivalent sparse real block matrix and
uses the corresponding `Y.H` system for the real-coordinate implicit adjoint.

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

The built-in `DistNetEnv` + `DistributionNetwork` implicit path has retained
physical-action gradient evidence. Its backward pass solves the selected
Z-bus residual adjoint in real/imaginary coordinates and
returns non-finite cotangents when the checked adjoint residual is invalid. The
scope, tolerances, non-smooth operations, and excluded outputs are recorded in
{doc}`../architecture/certifications/distnet-implicit-action-v1`. Selecting
`unrolled` and custom JAX networks are not blocked by a signature; they need
their own convergence checks and evidence for the study's operating domain.
The coupled case14 path has separate evidence at
{doc}`../architecture/certifications/trans-distnet-implicit-action-v1`.

Transmission Newton--Raphson uses `transmission_linear_solver` with the same
three solver names. The default `native_gmres` is portable across JAX CPU and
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
case300 native GMRES forward solve converged but its checked implicit adjoint
was invalid, so no gradient speed-up is claimed there; cuDSS produced a finite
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
```
