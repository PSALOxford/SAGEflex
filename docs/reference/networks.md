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
| Transmission-distribution | distribution + transmission state | both fixed-demand groups | distribution measurements plus transmission voltage, angle rad, line flow MVA | one-way active-P coupling |

The public P/Q and measurement boundary is float32 for all three blocks.
Copper-plate arithmetic is float32 throughout. Distribution and
transmission-distribution declare float64/complex128 internal solver precision
and require process-wide JAX x64 when constructed; importing their solver
modules alone does not change precision. The training header and run artifact
record this distinction.

`NetworkNumericPrecision` is optional metadata for a custom block. When it is
absent, the run artifact records the solver precision as undeclared instead of
guessing it.

The copper plate's capacity constraint belongs to `HEMS`, not to the block.
Likewise, voltage and line-flow limits are interpreted by the environment. A
network reports physics and status; the research task decides which outputs
become observations or constraints.

Distribution experiments use the built-in Z-bus forward solver and choose the
derivative implementation with `distribution_derivative`: `implicit` or
`unrolled`. The implicit derivative solves the converged fixed-point adjoint.
The unrolled option executes and differentiates the original fixed trace of at
most 20 Z-bus iterations, and reports the residual and iteration count from
that trace. It is numerical comparison evidence rather than a global guarantee
about root sensitivity.

The built-in `DistNetEnv` + `DistributionNetwork` implicit path has retained
physical-action gradient evidence. Its backward pass solves the fixed-point
adjoint in real/imaginary coordinates and
returns non-finite cotangents when the checked adjoint residual is invalid. The
scope, tolerances, non-smooth operations, and excluded outputs are recorded in
{doc}`../architecture/certifications/distnet-implicit-action-v1`. Selecting
`unrolled` and custom JAX networks are not blocked by a signature; they need
their own convergence checks and evidence for the study's operating domain.
The coupled case14 path has separate evidence at
{doc}`../architecture/certifications/trans-distnet-implicit-action-v1`.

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
