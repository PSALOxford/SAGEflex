# Add a network block

A network is an object selected when the environment is built. It must satisfy
`sageflex.envs.NetworkBlock`. No separate registration is required.

## Required boundary

The block declares static `meter_to_bus`, an
`injection_component_abs_limit`, optional `profile_requirements`, and these
pure methods:

```text
initial_state() -> fixed-shape PyTree
numeric_bounds(aggregate_p_abs_kW, aggregate_q_abs_kVAr)
step(state, p_kW, q_kVAr, profile_values=None) -> NetworkStep
```

`p_kW` and `q_kVAr` are exact float32 meter vectors `(A,)`. `NetworkStep`
contains next network state, scalar substation P/Q, `SolverStatus`, and a typed
fixed-shape measurement PyTree. Failure must be explicit; do not return stale
measurements as if a solve succeeded.

If the network owns fixed demand, declare its `ProfileRequirement` beside the
block. `init-data --config` then generates the corresponding CSV/schema
instructions.

Inject the instance through `environment_options["network"]` or construct it in a
project-local environment's `build_network`. Validate meter injections with
`sageflex.networks.api.validate_meter_injections`.

Run the focused contract checks and the executable tutorial:

```shell
uv run pytest tests/unit/envs/test_network_blocks.py -q
uv run --with nbmake pytest --nbmake \
  docs/tutorials/09_custom_network_block.ipynb -q
```

See {doc}`../custom-network-block` for the complete lossy-copper example and
{doc}`../reference/networks` for the maintained built-ins.
