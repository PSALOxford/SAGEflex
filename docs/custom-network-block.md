---
orphan: true
---

# Add a custom network block

A network block receives the total active and reactive power at each agent's
meter. It does not inspect agent/device-owned profiles, policies, or learner
state. A network may separately declare and use its
own fixed-demand schemas. The environment maps profile values to physical
solver arguments in `network_step`. This keeps a custom electrical model independent of
the MARL algorithm.

## The numerical boundary

For `A` meters, `solve_pf` receives two exact arrays:

- `p_kW`: float32 `(A,)`, positive for import and negative for export;
- `q_kVAr`: float32 `(A,)`, positive for reactive import and negative for
  reactive export.

`meter_to_bus` is int32 `(A,)`. It maps each row to a location understood by
the network. The environment builds the device-to-agent and reverse mappings
once, then sums device contributions before calling the network. Do not add a
device axis, zero padding, unit inference, or topology lookup inside `solve_pf`.

A custom block may expose static `numeric_precision` metadata using
`NetworkNumericPrecision`. This is not required for execution, but it lets the
run artifact distinguish public boundary dtypes from internal solver dtypes.
Without it, provenance reports solver precision as undeclared rather than
inferring from implementation details.

To opt into `training_device_ids`, also implement the host-only
`to_device(device)` method. A pure-JAX network can return `self`; compiled
constants follow JAX placement. A foreign solver must return a replica with
its handles, matrix arrays and workspace bound to that device. Copying an
opaque handle ID is not a device transfer. Construction runs before tracing;
`solve_pf` remains the same pure numerical interface. Single-device training
with the default `None` does not call `to_device`.

For GradMA/GradMAP, custom `step_arrays` overrides also accept the optional
fifth argument `adjoint_diagnostic`; custom `step_env` and `network_step`
overrides accept it as a keyword and forward it to the network. Normal calls
omit this keyword when it is `None`. Gradient learners supply a zero float32
scalar per environment, separate from actions and physical state.

An implicit custom `solve_pf` forwards that scalar to `attach_implicit_vjp`'s
optional `adjoint_diagnostic` argument. Its diagnostic cotangent reports any
raw nonfinite adjoint component before clearing, not a physical derivative.
A pure arithmetic or unrolled model may accept the argument without using it;
its diagnostic cotangent is zero. This is an explicit gradient-diagnostics
extension: existing custom overrides used with GradMA/GradMAP must update
their signatures; there is no reflection or exception fallback.

## Built-in distribution experiment choices

The built-in distribution environments keep case loading and the numerical
path in their explicit `EnvironmentParameters`:

```python
from sageflex.envs.distnet_env import EnvironmentParameters

environment_parameters = EnvironmentParameters(
    feeder_base_load_scale=0.2,
    distribution_power_flow="implicit_zbus",
    distribution_linear_solver="native_lu",
    distribution_derivative="implicit",
)
```

`feeder_base_load_scale` is a finite non-negative multiplier on the feeder
case's fixed base injections. It does not scale agent devices; the separate
`capacity_scale` does that. `distribution_power_flow` is `"explicit_zbus"`
or `"implicit_zbus"`. The latter retains sparse Y. For small systems,
`native_lu` can also cache the inverse as described in the
[network reference](reference/networks.md).
`distribution_linear_solver` defaults to `"native_lu"`. Alternatives are CPU
`"sparsax_klu"`, optional `"spineax_cudss"`, and the slower Krylov prototypes
`"native_gmres"` and `"native_bicgstab"`. See
{doc}`reproducibility/power-flow-solvers` for their limitations.
The supported representation/derivative pairs are
`explicit_zbus + implicit`, `explicit_zbus + unrolled`, and
`implicit_zbus + implicit`; sparse-Y unrolled is rejected during construction.
Training and evaluation use the same configured choices. The
built-in DistNet implicit path has scoped numerical evidence described in
{doc}`architecture/certifications/distnet-implicit-action-v1`. A custom block
is not rejected by an allowlist, but it needs its own convergence and gradient
checks before those results can be claimed for it.

For `TransDistNetEnv`, `transmission_power_scale=None` keeps automatic
calibration: the coupling gain is derived from the scaled feeder's zero-device
baseline so that baseline replaces the selected transmission load. Changing
`feeder_base_load_scale` therefore changes that derived gain. Set an explicit
`transmission_power_scale` when the gain must stay fixed across feeder-scale
experiments.

`TransDistNetEnv` uses a one-way PV-bus embedding: the feeder's active
substation power replaces the fixed active load at the selected transmission
bus, that bus has fixed voltage magnitude, and transmission-side reactive
power is solved by the NR system. There is no voltage feedback or repeated
transmission-distribution iteration.

The distribution network returns physical `line_current_A` measurements and
retains the configured current reference for plotting and custom logic. The
standard environments intentionally do not declare a distribution-current
constraint. A sibling `GridEnv` may convert those measurements into a custom
constraint without changing the network equations.

## Minimal lossy copper example

This example adds a fixed fractional active-power loss to the HEMS copper
plate. It returns the loss as a typed measurement for custom logic, without
adding voltage or line arrays.

```python
from flax import struct
import jax.numpy as jnp
import numpy as np

from sageflex.envs import HEMS
from sageflex.networks import (
    CopperPlateMeasurements,
    NetworkNumericBounds,
    PowerFlowOutput,
    SolverStatus,
)
from sageflex.networks.api import validate_meter_injections


@struct.dataclass
class LossyMeasurements(CopperPlateMeasurements):
    loss_kW: jnp.ndarray  # float32 scalar


@struct.dataclass
class LossyCopperNetwork:
    meter_to_bus: jnp.ndarray  # int32 (A,)
    profile_requirements: tuple = struct.field(pytree_node=False, default=())
    loss_fraction: float = struct.field(pytree_node=False, default=0.05)
    substation_import_limit_kW: float = struct.field(
        pytree_node=False, default=10.0
    )
    substation_export_limit_kW: float = struct.field(
        pytree_node=False, default=8.0
    )

    @property
    def injection_component_abs_limit(self) -> np.float32:
        # Leave headroom for ``sum(p_kW) + loss_kW`` in float32.
        limit = np.float32(
            np.finfo(np.float32).max / (1.0 + self.loss_fraction)
        )
        return np.nextafter(limit, np.float32(0.0), dtype=np.float32)

    @staticmethod
    def initial_solver_state() -> tuple:
        return ()

    def to_device(self, device):
        return self  # No foreign solver state.

    def numeric_bounds(
        self,
        aggregate_p_abs_kW: np.float32,
        aggregate_q_abs_kVAr: np.float32,
    ) -> NetworkNumericBounds:
        exact_p_bound = float(aggregate_p_abs_kW) * (
            1.0 + self.loss_fraction
        )
        p_bound = np.float32(exact_p_bound)
        if float(p_bound) < exact_p_bound:
            p_bound = np.nextafter(
                p_bound,
                np.float32(np.inf),
                dtype=np.float32,
            )
        return NetworkNumericBounds(
            substation_p_abs_kW=p_bound,
            substation_q_abs_kVAr=np.float32(aggregate_q_abs_kVAr),
            voltage_abs_pu=np.float32(1.0),
            line_current_abs_A=np.float32(0.0),
            line_flow_abs_MVA=np.float32(0.0),
        )

    def solve_pf(self, p_kW, q_kVAr, *, solver_state=None) -> PowerFlowOutput:
        p_kW, q_kVAr = validate_meter_injections(
            p_kW, q_kVAr, self.meter_to_bus.shape[0]
        )
        loss_kW = jnp.sum(jnp.abs(p_kW), dtype=jnp.float32) * self.loss_fraction
        substation_p_kW = jnp.sum(p_kW, dtype=jnp.float32) + loss_kW
        substation_q_kVAr = jnp.sum(q_kVAr, dtype=jnp.float32)
        finite = jnp.all(
            jnp.stack(
                (
                    jnp.all(jnp.isfinite(p_kW)),
                    jnp.all(jnp.isfinite(q_kVAr)),
                    jnp.isfinite(substation_p_kW),
                    jnp.isfinite(substation_q_kVAr),
                    jnp.isfinite(loss_kW),
                )
            )
        )
        return PowerFlowOutput(
            solver_state=(),
            substation_p_kW=substation_p_kW,
            substation_q_kVAr=substation_q_kVAr,
            status=SolverStatus(
                converged=finite,
                residual=jnp.where(finite, 0.0, jnp.inf).astype(jnp.float32),
                iterations=jnp.asarray(1, dtype=jnp.int32),
            ),
            measurements=LossyMeasurements(loss_kW=loss_kW),
        )
```

Select it before compilation by passing the instance when the environment is
built:

```python
network = LossyCopperNetwork(
    meter_to_bus=jnp.arange(num_agents, dtype=jnp.int32)
)
env = HEMS(..., network=network)
```

HEMS accepts this network because `LossyMeasurements` refines the copper-plate
measurement type and the network declares the capacity parameters HEMS uses.

## Declare network-owned time series beside the network

A network with time-varying fixed demand publishes explicit
`profile_requirements`. Each requirement owns a `ProfileSchema` plus the exact
network load targets. `sageflex init-data --config ...` reads that schema to
generate its CSV template; the runtime checks that the provider and installed
network name exactly the same targets.

When a config passes a custom block as `environment_options["network"]`, data setup,
verification, sweep preflight, and runtime construction all read that exact
instance's `profile_requirements`. They do not infer its columns from
an environment label or require a CLI registration entry.
Finite NumPy/JAX array fields are preserved in the run's resolved configuration,
including their shape and dtype. Define the block in the config or an imported
project-local module so saved-run evaluation can reconstruct it.

```python
from sageflex.data import (
    ProfileRequirement,
    ProfileSchema,
    ProfileSignal,
    ProfileTarget,
)


fixed_demand_schema = ProfileSchema(
    group="campus_network_demand",
    signals=(
        ProfileSignal("demand", "unitless", minimum=0.0, maximum=1.0),
    ),
)

profile_requirements = (
    ProfileRequirement(
        schema=fixed_demand_schema,
        target_kind="network",
        targets=tuple(
            ProfileTarget(
                target_index=index,
                owner_index=index,
                agent_name=None,
                device_name=None,
                network_target_name=f"bus_{bus}",
                scale=1.0,
            )
            for index, bus in enumerate(fixed_load_buses)
        ),
    ),
)
```

In the environment's `network_step`, read
`state.profile_values["campus_network_demand"]["demand"]` and pass the array to
`solve_pf` through a physical keyword argument. Its shape is exactly the number
of declared fixed-load targets. File I/O and source-ID assignment happen before
tracing; the network receives only fixed-shape JAX arrays. Do not model these
loads as fake agents or add their data columns to the CLI.

A network with genuinely different measurements or constraints needs a sibling
environment class that inherits `GridEnv` (imported from `sageflex.envs`) and
implements `build_network`, `network_step` and `constraints`.
`network_step(state, meter_p_kW, meter_q_kVAr)` calls the physical block and
returns `(next_state, power_flow_output, voltage_observation)`. It updates only the
network fields of `state`; the common `step_env` assembles device fields,
profiles and time. `voltage_observation` is float32 `(num_devices,)` in device
order. Put violation equations in `constraints`, not in the physical solve.
Use the closest of `HEMS`, `DistNetEnv`, or `TransDistNetEnv` as a readable
reference, but inherit directly from `GridEnv` rather than another concrete
environment. Keep parameter validation, constraint names, network construction,
finite normalisation checks, and measurement interpretation together in that
module.
These pre-1.0 research interfaces do not use a registry, task object, or
additional runtime dispatch layer.

`injection_component_abs_limit` is a finite positive `np.float32` construction
limit. It is compared component-wise with P in kW and Q in kVAr; it is a numeric
domain limit, not a new physical unit. It must cover the absolute value of every
meter and aggregate P/Q input that the network can process safely, including
headroom for its own intermediate arithmetic. SAGEflex checks that the configured
device bounds fit below this limit before tracing; the network still reports any
runtime non-finite result as a failed solve.

`numeric_bounds(aggregate_p_abs_kW, aggregate_q_abs_kVAr)` receives the
experiment-specific, reduction-safe aggregate input magnitudes as exact
`np.float32` scalars. It returns exact scalar bounds for every successful
substation P/Q output, voltage magnitude, line-current component, and
transmission line flow. Set a measurement bound to zero only when that
measurement does not exist. A lossy or otherwise transforming network must
include its own arithmetic and directed rounding, as above; the environment
does not assume that output P/Q equals input P/Q. The network must report
`converged=False` whenever a runtime output leaves its declared successful
domain. Standard environments check the same bounds independently and reject a
constraint or observation normalization that could overflow before JAX
tracing.

## Failure and KPI rules

Return `converged=False` for numerical failure or any non-finite physical
output. Keep the real residual and measurements for diagnostics. The standard
environment then applies its declared finite solver-failure penalty,
terminates the task, and marks affected physical constraints inapplicable.
Never replace a failed voltage, flow, or loss with a nominal value.

For a multi-solver network, keep typed sub-statuses in the measurement tree.
Use the overall logical conjunction for `PowerFlowOutput.status`; use each
sub-status only for the KPIs produced by that solver.

## What to test

At minimum, test:

1. exact P/Q shape, dtype, units, and sign with eager and `jax.jit` calls;
2. exact scalar `np.float32`, positive, finite
   `injection_component_abs_limit`, with a safe boundary case accepted and a
   meter or aggregate bound above the limit rejected before tracing;
3. exact non-negative finite `NetworkNumericBounds` covering successful
   substation P/Q and measurement components after network-specific
   transformations;
4. the meter map and substation P/Q on a small hand-computable case;
5. converged, forced-failure, and non-finite paths;
6. termination, finite penalty, diagnostics, and KPI applicability;
7. compilation time, steady-state throughput, and peak memory on a
   representative experiment.

The network is not known to have useful gradients merely because it uses JAX.
Claim gradients only after versioned numerical evidence records the
environment, network, tested inputs, requested outputs, convergence, and
derivative comparisons.
