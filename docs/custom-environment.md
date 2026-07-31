# Custom environments

This guide describes the runtime contract a custom SAGEflex environment must
keep. Data is validated and loaded before environment construction;
environments consume episode batches and must not open, resample, repair, or
reinterpret CSV files.

## Register an environment

For an environment that keeps the built-in device and network behavior,
subclass and register `DistNetEnv`:

```python
from sageflex.envs.distnet_env import DistNetEnv
from sageflex.envs.registry import register_env


@register_env("myenv-v0")
class MyEnv(DistNetEnv):
    """Experiment-specific distribution environment."""
```

Import the module from the experiment config so the decorator runs, then
select it with `env_name`:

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
    profile_data={
        "path": "data/myenv",
        "shared": {
            "agent": False,
            "demand": False,
            "solar": False,
        },
    },
    episodes_per_batch=8,
    test_prop=0.25,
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
                dict(
                    type="demand",
                    device_name="demand_main",
                    peak_power_kW=4.0,
                ),
                dict(
                    type="solar",
                    device_name="solar_main",
                    peak_power_kW=3.0,
                ),
            ],
        ),
    ],
)
```

`make_training_env` chooses `env_name` when provided. Otherwise a registered
`network_name` is selected directly, or `DistNetEnv` treats it as a topology.

## Provider injection

The train/test entrypoints build one Grain provider from:

- `config.agent_configs`;
- `config.profile_data`;
- episode length, storage, split, batch-size, and seed settings.

They assign it to `config.episode_provider` before constructing the
environment. A custom constructor accepts and forwards that provider:

```python
class MyEnv(DistNetEnv):
    def __init__(self, agent_configs, *, episode_provider, **kwargs):
        super().__init__(
            agent_configs=agent_configs,
            episode_provider=episode_provider,
            **kwargs,
        )
```

Do not construct a second provider inside the environment.

## Dimensions and batch contract

Keep these dimensions distinct:

- `A`: logical agents and meter tariffs;
- `D`: all physical devices, including passive demand and solar;
- `C`: controllable battery, heat-pump, and generator devices.

Every compact Grain leaf is `float32 (B, P_group, T)`:

```text
episode_batch["agent"]["import_price"]
episode_batch["agent"]["export_price"]
episode_batch["demand"]["demand"]
episode_batch["solar"]["solar"]
episode_batch["heat_pump"]["outdoor_temp"]  # when used
```

Agent and device layouts map configured targets to compact source rows. These
layouts are static provider metadata, not batch leaves. With `shared=True`,
`P_group` remains one even when several targets use the profile.

Environment state contains current values only:

```text
p_imp, p_exp:                 float32 (A,)
demand, solar, outdoor_temp:  float32 (D,)
actions and policy rows:      sized by C
```

Full `(P_group, T)` or `(D, T)` histories remain outside state and
`jax.lax.scan`. Current profile slices may be gathered into transient arrays.

If a custom environment requires another time series, extend the exact schema,
compact batch, static layout, and current-step mapping together. Do not read an
optional column or provide a runtime default.

## Physical accounting contract

The built-in device contribution convention is:

```text
demand       +demand
solar        -solar
battery      actual battery power
heat_pump    actual heat-pump power
gen          -actual generation
```

All owned-device contributions are summed to `float32 (A,)` meter load.
Import/export prices are agent-level signals and are applied once after this
aggregation. Local degradation, comfort, and generator costs are then added.

Passive devices have no actions and do not add policy-observation rows. Their
aggregated net demand is gathered by owner when controllable-device
observations are assembled.

## Required invariants

Construction or stepping should fail if:

- provider agent/device counts differ from the flattened config;
- provider `episode_length` differs from `round(hours / dt)`;
- a batch leaf is not exactly `float32 (B, P_group, T)`;
- a layout length or source index is invalid;
- agent tariffs are not `float32 (A,)`;
- current device signals are not `float32 (D,)`;
- an agent has no controllable device;
- passive devices define action fields;
- the batch pytree or scan-carry shapes change across steps.

Do not tile shared profiles, pad irrelevant histories, truncate timelines, or
put mappings into the batch.

## Tests

A focused custom-environment suite should cover:

1. registration and factory construction;
2. provider count and episode-length mismatches;
3. exact compact batch groups, shapes, and dtypes;
4. `shared=True` retaining one profile for several targets;
5. passive blocks contributing power but no action/observation rows;
6. agent-level net metering and tariff application;
7. a jitted, vmapped reset and complete `lax.scan`;
8. state fields containing no episode histories.

Run:

```bash
uv run pytest tests/unit/envs -q
uv run src/train.py --config conf/ippo_myenv.py
```

See the [Dataset Authoring Guide](tutorials/06_dataset_authoring.md) and
[Runtime Data Validation](data-validation.md).
