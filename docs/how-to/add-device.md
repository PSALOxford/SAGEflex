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
the physical units of your block. The charger in the EV example uses
the same metadata layout as the built-in devices.

`observe` receives `remaining_episode_fraction`, not a step count. It is
`max(1, episode_length - observation_time) / episode_length`, where observation
time is capped at the last profile sample. Built-in terminal urgency divides
the target gap by this fraction and a device-specific scale.

Every dynamic result is float32 with exact plan size. The block must declare
finite construction bounds; SAGEflex will not infer safe meter or reduction
bounds from observed samples.

A profile-backed type must define its schema beside the `DeviceSpec`. The
schema fixes group name, canonical signals, units, ranges, and any config scale
parameter. `verify-data --config` reads that same declaration.

## EV charger example

In {doc}`../tutorials/4_customisation`, the
{download}`charger module <../../demonstration_projects/ev_charging/devices/charger.py>`
defines the device and its profile schema. `ChargingEnv` adds the charger to
the devices supported by `DistNetEnv`.

```{literalinclude} ../../demonstration_projects/ev_charging/envs/charging_env.py
:language: python
:start-at: class ChargingEnv(
:end-at: device_specs =
```

Check the energy delivered during a visit and confirm that charging stops
at departure. Test the device update with individual inputs and under
`jax.jit` and `jax.vmap`. See {doc}`../reference/devices` for the units
and constraints of the built-in devices.
