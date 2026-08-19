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
| Distribution | stateless public wrapper | fixed feeder demand | phase/bus voltage pu, line current A, meter voltage pu | named feeder and selected PF mode |
| Transmission-distribution | feeder + transmission state | both fixed-demand groups | feeder measurements plus transmission voltage, angle rad, line flow MVA | one-way active-P coupling |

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

Distribution solver modes are `forward`, `implicit_bicgstab`, and `unrolled`.
The implicit name reflects the actual BiCGSTAB adjoint solve. Choose a mode as
an explicit experiment parameter and record it with the run.

Only the exact built-in `DistNetEnv` + `DistributionNetwork` path in
`implicit_bicgstab` mode currently has an action-gradient certificate. Its
backward pass solves the fixed-point adjoint in real/imaginary coordinates and
returns non-finite cotangents when the checked adjoint residual is invalid. The
scope, tolerances, non-smooth operations, and excluded outputs are recorded in
{doc}`../architecture/certifications/distnet-implicit-action-v1`. Selecting
`unrolled` or implementing a custom JAX network does not inherit that
certificate.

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
failure propagation, typed measurements, bounds, and coupled-environment
semantics. The repository does not currently record an independent external
validation campaign for the JAX wrappers. Report the named case, solver mode,
tolerances, source commit, and residuals with any result.

Follow {doc}`../how-to/add-network` for a minimal implementation. Network-owned
profiles are distinct from agent/device profiles and must be declared by the
block or environment build contract.
