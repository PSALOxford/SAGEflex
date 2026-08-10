# Add a device

A new device is a physical block plus one immutable `DeviceSpec`. Add it only
when the device needs new physics; a new dataset alone does not require Python.

## Interfaces involved

- physical block: `src/sageflex/envs/env_blocks.py` or a project environment module;
- schema and execution metadata: `DeviceSpec` from `sageflex.envs`;
- selected catalog: the environment class attribute `device_specs`;
- optional profile schema: `ProfileSchema` and `ProfileSignal` from
  `sageflex.data`.

## Required contract

A controllable block supplies `from_config`, `observe`, `numeric_bounds`, and
`step`; it is a registered JAX PyTree and declares a positive static
`action_dim`. A passive block supplies `from_config`, `numeric_bounds`, and an
exact-size `step_batch`, with no action, physical-state, or constraint fields.

Every dynamic result is float32 with exact plan size. The block must declare
finite construction bounds; SAGEflex will not infer safe meter or reduction
bounds from observed samples.

A profile-backed type must define its schema beside the `DeviceSpec`. The
schema fixes group name, canonical signals, units, ranges, and any config scale
parameter. `init-data --config` reads that same declaration.

## Select the device explicitly

```python
from sageflex.envs.device_catalog import DEVICE_SPECS
from sageflex.envs import HEMS

class ResearchHEMS(HEMS):
    device_specs = (*DEVICE_SPECS, MY_DEVICE_SPEC)
```

There is no decorator, subclass scan, or dynamic registry.

## Verify

Test one physical equation eagerly, then the exact batch under `jax.jit` and
`jax.vmap`, then build the environment with a real config and verified data:

```shell
uv run pytest tests/unit/envs/test_env_blocks.py -q
uv run pytest tests/unit/envs/test_device_batch_plans.py -q
```

Download the maintained {download}`fixed-load implementation
<../tutorials/examples/research_hems.py>` and inspect `BlockFixedLoad` plus
`FIXED_LOAD_SPEC`; the same file shows the environment class that selects it.
The exact-size batch regression lives in
`tests/unit/envs/test_device_batch_plans.py`. The full walkthrough is in
{doc}`../custom-environment` under “Add a device type”. See
{doc}`../reference/devices` for built-in units and constraints.
