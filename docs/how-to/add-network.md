# Add a network block

A network is an object selected when the environment is built. It must satisfy
`sageflex.envs.NetworkBlock`. No separate registration is required.

## Network interface

Declare the meter mapping `meter_to_bus`, the injection bound
`injection_component_abs_limit` and the tuple `profile_requirements`.
Use `profile_requirements = ()` when the network needs no time series.
Implement the following methods.

```text
initial_solver_state() -> fixed-shape numerical PyTree
numeric_bounds(aggregate_p_abs_kW, aggregate_q_abs_kVAr) -> NetworkNumericBounds
solve_pf(p_kW, q_kVAr, *, solver_state=None) -> PowerFlowOutput
to_device(device) -> NetworkBlock
```

SAGEflex calls `to_device` on the host to bind solver resources to a
device. A pure JAX implementation can return `self`.

`p_kW` and `q_kVAr` are float32 vectors with one entry per meter.
Positive values represent imports. `PowerFlowOutput`
contains a numerical `solver_state`, scalar slack P/Q, `SolverStatus`, and a typed
fixed-shape measurement PyTree. Failure must be explicit; do not return stale
measurements as if a solve succeeded.

If the network owns fixed demand, declare its `ProfileRequirement` beside the
block. `verify-data --config` checks the corresponding CSV columns. The environment
passes current profile arrays through explicit physical keyword arguments in
its `network_step`; `solve_pf` does not read a profile dictionary.
See {doc}`solve-power-flow` for standalone calls.

Inject the instance through `environment_options["network"]` or construct it in a
project-local environment's `build_network`. Validate meter injections with
`sageflex.networks.api.validate_meter_injections`.

Run the network contract checks:

```shell
uv run pytest tests/unit/envs/test_network_blocks.py -q
```

See {doc}`../reference/networks` for the built-in network models.
The {doc}`EV charging project <../tutorials/4_customisation>` keeps the
distribution power flow and adds a shared import limit in the environment.
