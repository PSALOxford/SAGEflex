# Add a device

A new device is a physical block plus one immutable `DeviceSpec`. Add it only
when the device needs new physics; a new dataset alone does not require Python.

## Interfaces involved

- physical model: the matching module in `src/sageflex/devices/` or a project module;
- schema and execution metadata: `DeviceSpec` from `sageflex.envs`;
- selected catalog: the environment class attribute `device_specs`;
- optional profile schema: `ProfileSchema` and `ProfileSignal` from
  `sageflex.data`.

## Required contract

A controllable block must supply `from_config`, `get_action_space`,
`initial_state_bounds`, `metadata_values`, `observe`, `numeric_bounds`, and
`step`. Register it as a JAX PyTree and declare a positive, static `action_dim`.

A passive block must supply `from_config`, `metadata_values`, `numeric_bounds`,
and an exact-size `step_batch`. It has no action, physical-state, or constraint
fields.

| Tuple hook | Return order |
| --- | --- |
| `metadata_values` | `(max_power, capacity, setpoint, deadband)` |
| `initial_state_bounds` | `(initial, lower, upper, perturbation_scale)` |
| `observe` | `(resource_fraction, urgency)` |

The construction code in `env_tools/builder.py` reads these tuples. Follow
the physical units of your block. The storage example uses `0.0, 1.0` for
setpoint and deadband because it has no temperature target; these entries
keep the shared metadata layout, not a thermal model for the battery.

`observe` receives `remaining_episode_fraction`, not a step count. It is
`max(1, episode_length - observation_time) / episode_length`, where observation
time is capped at the last profile sample. Built-in terminal urgency divides
the target gap by this fraction and a device-specific scale.

Every dynamic result is float32 with exact plan size. The block must declare
finite construction bounds; SAGEflex will not infer safe meter or reduction
bounds from observed samples.

A profile-backed type must define its schema beside the `DeviceSpec`. The
schema fixes group name, canonical signals, units, ranges, and any config scale
parameter. `init-data --config` reads that same declaration.

## Select the device explicitly

```python
from sageflex.devices import DEVICE_SPECS
from sageflex.envs import HEMS

class ResearchHEMS(HEMS):
    device_specs = (*DEVICE_SPECS, MY_DEVICE_SPEC)
```

## Minimal controllable example

Create a project with `sageflex init my-project`. Save
{download}`ideal_storage.py <../tutorials/examples/ideal_storage.py>` in
`my-project/devices/` and {download}`ideal_storage_experiment.py
<../tutorials/examples/ideal_storage_experiment.py>` in `my-project/conf/`.
The config uses `from devices.ideal_storage import StorageHEMS`.
This lossless storage example
uses one continuous action and one scalar energy state; it has no degradation,
terminal target, or learning-signal constraints. Use it to check how to add a
device. Do not use it as a replacement for the built-in battery model or as a
performance baseline.

Its transition is explicit:

1. map the action to requested signed kW;
2. limit achievable power by available energy and free capacity;
3. update energy in kWh using `dt` in hours;
4. return the four accounting fields below as a JAX PyTree.

| Return field | One-device shape/dtype | Meaning |
| --- | --- | --- |
| `next_phys_state` | scalar `float32` | Next value of `DeviceSpec.state_field`; kWh here |
| `net_load_contrib` | scalar `float32` | Import-positive meter contribution, kW |
| `actual_power` | scalar `float32` | Realised device power, kW; generation models may use a different sign from the meter |
| `raw_cost` | scalar `float32` | Device-local interval cost, GBP; **do not** add meter tariff cost again |

The example defines its own `StorageStep` with these fields. There is no need
to inherit a result class. If you declare constraints, also return the signed
raw/normalized margin fields named by each `ConstraintSpec`; positive means
violated. SAGEflex derives violations with ReLU and separately reports whether
each constraint applies. Terminal applicability does not erase raw signals.
Built-in blocks set terminal margins to zero before the final transition;
follow that convention if you also want zero raw terminal violations then.

The coordinator vmaps `step` over exact-size typed groups: `raw_action` has
shape `(action_dim,)`, each result becomes `(N_group,)`, and every device reads
the same previous state. `action_dim` is static; physical parameter arrays are
PyTree leaves. Do not put file I/O or dynamic component discovery in `step` or
`observe`. Do not convert JAX tracers to Python numbers in these methods.

The standard state slots are `stored_energy_kWh`, `indoor_temperature_degC`, and
`previous_generator_power_kW`; the example uses `stored_energy_kWh` in kWh. Additional task
memory belongs in environment `user_state`. A genuinely new first-class
physical state layout requires an environment/transition extension, not merely
an arbitrary `state_field` string.

After saving both files, check the device and train the policy.

```shell
cd my-project
JAX_PLATFORMS=cpu uv run python -m devices.ideal_storage
uv run sageflex init-data --config conf/ideal_storage_experiment.py
uv run sageflex verify-data data/ideal-storage --config conf/ideal_storage_experiment.py
JAX_PLATFORMS=cpu uv run sageflex train conf/ideal_storage_experiment.py
```

In `init-data`, request **1 hour**, **15 minutes**, **8 episodes**, and answer
**no** to custom data. Only agent tariff data is required; this storage device
has no external time series. Accept the displayed default-data transformation
warning only if it suits your experiment. The first command checks the equation
eagerly, under `jit`, and under `jit(vmap(...))`; training then checks integration
through the actual environment and learner.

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
