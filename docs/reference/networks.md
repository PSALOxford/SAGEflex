# Network model contracts

`NetworkBlock` is the stable boundary between meter physics and an electrical
network. Concrete numerical models and their measurement pytrees are
provisional.

## Required boundary

A network provides:

- `profile_requirements`: immutable network-owned time-series schemas;
- `initial_state()`: one fixed-structure JAX PyTree;
- `step(state, p_kW, q_kVAr, profile_values) -> NetworkStep`;
- `injection_component_abs_limit`: finite per-meter input domain;
- `numeric_bounds(...)`: successful-output bounds used before tracing.

Inputs are exact finite `float32 (A,)` arrays. Active power is import-positive;
reactive power is positive demand. `NetworkStep` reports next network state,
substation P in kW, substation Q in kVAr, typed measurements, and a
`SolverStatus` with convergence, residual, and iteration count. Failure is
never replaced by stale successful physics.

## Built-in blocks

| Block | State | Profiles | Outputs | Important approximation |
| --- | --- | --- | --- | --- |
| Copper plate | stateless | none | summed P/Q, unit voltage | no topology or losses |
| Distribution | stateless public wrapper | fixed distribution demand | phase/bus voltage pu, line current A, meter voltage pu | named distribution, Z-bus power flow, and derivative mode |
| Transmission-distribution | distribution + transmission state | distribution demand; transmission demand only for unreplaced loads | distribution measurements plus transmission voltage, angle rad, line flow MVA | one-way active-P coupling |

The public P/Q and measurement boundary is float32 for all three blocks.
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
`native_gmres`, `native_bicgstab`, or optional `spineax_cudss`; the cuDSS
choice requires `implicit_zbus`. Sparse-Y convergence additionally checks the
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
`transmission_max_iterations`, and exposes only the checked converged-root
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
feeders. This is representative numerical evidence, not validation against an
external production power-flow package or a proof of global convergence.
Report the named case, derivative mode, tolerances, source commit, and
residuals with any result.

Follow {doc}`../how-to/add-network` for a minimal implementation. Network-owned
profiles are distinct from agent/device profiles and must be declared by the
block or environment build contract.
