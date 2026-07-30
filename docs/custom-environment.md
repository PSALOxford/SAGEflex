# Custom environments

This guide covers the runtime contract a custom SAGEflex environment must keep.
Experiment data is loaded before environment construction; environments consume
episode batches and must not open, remap, resample, or repair CSV files.

## Register an environment

For an environment that keeps the existing device and network behavior,
subclass `DistNetEnv` and register it:

```python
from sageflex.envs.distnet_env import DistNetEnv
from sageflex.envs.registry import register_env


@register_env("myenv-v0")
class MyEnv(DistNetEnv):
    """Experiment-specific distribution environment."""
```

Import the module from the experiment config so the decorator runs, then select
the registered environment with `env_name`. `network_name` remains the topology
selector:

```python
import mypackage.my_env

config = dict(
    algorithm="ippo",
    env_name="myenv-v0",
    network_name="ieee13",
    action_type="continuous",
    seed=42,
    episode_length=96,
    data_storage="auto",
    env_kwargs={"hours": 24, "dt": 0.25},
    device_data={
        "battery": {
            "path": "data/myenv/battery.csv",
            "shared": False,
        },
    },
    episodes_per_batch=8,
    test_prop=0.25,
    learning_rate=3e-4,
    num_envstep_per_update=96,
    num_primal_steps=10,
    ppo_epochs=4,
    num_minibatches=1,
    agent_configs=[
        dict(
            agent_name="home_0",
            devices=[
                dict(
                    type="battery",
                    device_name="battery_main",
                    capacity=8.0,
                    max_power=3.5,
                    end_soc_target=4.0,
                ),
            ],
        ),
    ],
)
```

`make_training_env` chooses `env_name` when it is provided. Without
`env_name`, a registered `network_name` is selected directly; otherwise
`DistNetEnv` uses `network_name` as a network topology.

## Provider injection

`src/train.py` and `src/test.py` build one Grain-backed episode provider from:

- `config.agent_configs`
- `config.device_data`
- `config.episode_length`
- `config.data_storage`
- split, batch-size, and seed settings

The factory assigns it to `config.episode_provider` before constructing the
environment. The environment constructor must accept `episode_provider` and
pass it to its base class:

```python
class MyEnv(DistNetEnv):
    def __init__(self, agent_configs, *, episode_provider, **kwargs):
        super().__init__(
            agent_configs=agent_configs,
            episode_provider=episode_provider,
            **kwargs,
        )
```

Do not construct a second provider inside the environment. Doing so can change
the device assignment, split, normalization statistics, or random order.

## Episode batch contract

Let `B` be batch size, `D` the number of concrete config devices, `T` the
episode length, and `P_type` the selected source-profile count for one device
type. Episode data is a typed nested pytree:

```text
episode_batch[device_type][signal]: float32 (B, P_type, T)
```

Battery and generator branches contain `import_price`, `export_price`,
`demand`, and `solar`. Heat-pump branches additionally contain
`outdoor_temp`. With `shared=True`, `P_type` is one even when several concrete
devices use that profile.

The provider owns two small pieces of mapping metadata for each type:

- type-local configured devices to global concrete-device indices;
- type-local configured devices to compact profile indices.

They are not Grain batch leaves and are not copied for every episode. The
environment uses them to gather one current profile slice and scatter it into
the fixed global `D` order.

Custom environment state must contain physical state and current timestep
values only. Current concrete-device signals have shape `(D,)`; full
`(D, T)` or `(P_type, T)` histories must remain outside the state. This keeps a
vmapped state at `(B, D)` for current device vectors instead of carrying
episode histories through `jax.lax.scan`.

Only the heat-pump branch owns outdoor-temperature history. A transient
per-step `(D,)` workspace may be needed by a fixed observation interface, but
battery and generator temperature histories must not be created or stored.

If a custom environment requires another time series, extend the exact device
schema, typed Grain batch, mapping, current-step scatter, and environment
together. Do not read an optional column or supply a runtime default.

## Physical accounting contract

Each concrete device receives its own `demand` and `solar` row. Its net-load
contribution is combined with its controllable power, and all owned device
contributions are then summed at the logical-agent meter. A whole-home baseline
copied onto several devices is counted several times.

The built-in environments bill each concrete device with its own compact
profile tariff, then sum device costs to logical-agent order. This gives every
configured tariff row explicit semantics. A custom environment that needs
household-level net metering should replace this accounting rule explicitly
and test it.

## Required invariants

Construction should fail when:

- provider `num_devices` differs from the flattened config device count;
- provider `episode_length` differs from `round(hours / dt)`;
- a Grain batch leaf is not exactly `(B, P_type, T)` `float32`;
- the mapping length differs from the configured device count for its type;
- a compact profile index is outside `[0, P_type)`;
- the batch pytree or leaf shapes change across epochs.

Do not tile profiles, pad temperature histories, truncate a timeline, or put
mapping metadata into the batch. The provider resolves compact profile order;
the environment performs only the defined current-step gather/scatter.

For JAX transforms:

- every mapped batch leaf has the leading `B` axis;
- mapping metadata is static and unbatched;
- every time-major scan input has the leading `T` axis;
- scan carry state has the same pytree and leaf shapes at every step;
- no jitted function should capture a mutable Python batch as a constant.

## Tests

A focused custom-environment suite should cover:

1. registration and factory construction;
2. provider/device-count and episode-length mismatch failures;
3. a Grain batch with the expected typed pytree and compact shapes;
4. `shared=True` retaining one profile while mapping several devices;
5. a jitted, vmapped reset and one complete `lax.scan`;
6. state fields containing no full episode histories;
7. one `step_env` call with the standard output and info schema;
8. any changed demand/solar or tariff accounting.

Run:

```bash
uv run pytest tests/unit/envs -q
uv run src/train.py --config conf/ippo_myenv.py
```

CSV authoring and strict startup checks are documented in the
[Dataset Authoring Guide](tutorials/06_dataset_authoring.md) and
[Device-data validation](data-validation.md).
