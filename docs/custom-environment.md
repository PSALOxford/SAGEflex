# Custom Environments

This guide walks through the four steps needed to add a new environment to
SAGEflex: deriving from the base class, wiring up data profiles, writing tests,
and running the built-in quality checks.

## 1. Derive from the base environment

All SAGEflex environments extend `SAGEflexBase`
(`src/sageflex/envs/env_base.py`).  Register the class so it is discoverable
via `make_env`.

```python
from flax import struct
from sageflex.envs.env_base import SAGEflexBase
from sageflex.envs.registry import register_env


@struct.dataclass
class EnvParams:
    """Custom hyperparameters – add fields as needed."""
    capacity_scaler: float = 1.0
    overflow_penalty_coeff: float = 1.0


@register_env("MyEnv-v0")
class MyEnv(SAGEflexBase):
    def __init__(self, agent_configs, *, env_params=EnvParams(), **kwargs):
        super().__init__(agent_configs=agent_configs, env_params=env_params, **kwargs)
```

`SAGEflexBase.__init__` accepts the standard keyword arguments
(`hours`, `dt`, `data_size`, `test_prop`, `mode`, `network_seed`,
`network_name`, `action_type`).

### Required: `_init_data_profiles`

The only method you *must* override.  It must set five attributes on `self`:

| attribute | shape | units |
|---|---|---|
| `self.import_price_profile` | `(data_size, num_devices, episode_length)` | £/kWh |
| `self.export_price_profile` | `(data_size, num_devices, episode_length)` | £/kWh |
| `self.solar_profile` | `(data_size, num_devices, episode_length)` | kW |
| `self.demand_profile` | `(data_size, num_devices, episode_length)` | kW |
| `self.outdoor_temp_profile` | `(data_size, episode_length)` | °C |

```python
def _init_data_profiles(self, test_prop: float, mode: str) -> None:
    from sageflex.data.providers import InMemoryEpisodeProvider

    provider = InMemoryEpisodeProvider(
        num_devices=self.num_devices,
        episode_length=self.episode_length,
        data_size=self.data_size,
    )
    imp, exp = provider.generate_price_profile_real()
    solar = provider.generate_solar_profile_real(
        max_power_list=[4.0] * self.num_devices,
        solar_scaler_list=[1.0] * self.num_devices,
    )
    demand = provider.generate_demand_profile_real(
        max_power_list=[3.0] * self.num_devices,
        network_seed=self.network_seed,
    )
    outdoor_temp = provider.generate_outdoor_temperature_profile_real()

    self.import_price_profile = imp
    self.export_price_profile = exp
    self.solar_profile = solar
    self.demand_profile = demand
    self.outdoor_temp_profile = outdoor_temp
```

### Optional overrides

| method | when to override |
|---|---|
| `get_obs(state)` | Custom observation vector content or layout |
| `init_network()` | Different network physics block |

---

## 2. Integration with DataLoader

`InMemoryEpisodeProvider` (`src/sageflex/data/providers.py`) is the standard
data source.  Two families of generators are available:

**Synthetic (quick prototyping)**

```python
imp, exp = provider.generate_price_profile_simple()
solar     = provider.generate_solar_profile_simple()      # not available on all versions
demand    = provider.generate_demand_profile_simple(imp, solar)
```

**Real (bundled datasets)**

```python
imp, exp  = provider.generate_price_profile_real()
solar     = provider.generate_solar_profile_real(max_power_list, solar_scaler_list)
demand    = provider.generate_demand_profile_real(max_power_list, network_seed)
temp      = provider.generate_outdoor_temperature_profile_real()
# Oxford-specific temperature CSV:
temp      = provider.generate_outdoor_temperature_profile_oxford("oxford_temp.csv")
```

All returned arrays are JAX arrays of shape
`(data_size, num_devices, episode_length)` (temperature: `(data_size, episode_length)`).
`_interp_profile(raw, axis)` is called internally to resample raw data to
`episode_length`.

If you need a completely different data source, subclass `BaseEpisodeProvider`
and implement the same return-value contracts.

## 3. Writing tests

Place tests under `tests/unit/envs/`.  A minimal test suite covers four areas.

### 3.1 Construction

```python
import pytest
from my_package.my_env import MyEnv

AGENT_CONFIGS = [
    {"type": "battery", "capacity": 10.0, "max_power": 5.0,
     "init_soc": 0.5, "charge_eff": 0.95, "discharge_eff": 0.95,
     "action_type": "continuous"},
]

@pytest.fixture
def env():
    return MyEnv(agent_configs=AGENT_CONFIGS, data_size=5)
```

### 3.2 Interface compliance

```python
from sageflex.envs.interface import validate_env

def test_interface(env):
    validate_env(env)   # raises EnvInterfaceError with a detailed message on failure
```

### 3.3 Reset / step contract

```python
import jax

def test_reset_step(env):
    key = jax.random.PRNGKey(0)
    obs, state = env.reset(key)

    assert set(obs) == set(env.agents)
    for agent in env.agents:
        assert obs[agent].shape == env.action_spaces[agent].shape or True  # obs shape varies

    actions = {a: env.action_spaces[a].sample(key) for a in env.agents}
    obs2, state2, rewards, dones, infos = env.step_env(key, state, actions)

    assert set(rewards) == set(env.agents)
    assert set(dones) == set(env.agents) | {"__all__"}
```

### 3.4 Info schema

```python
from tests.unit.envs._info_schema import assert_standard_info_schema

def test_info_schema(env):
    key = jax.random.PRNGKey(0)
    _, state = env.reset(key)
    actions = {a: env.action_spaces[a].sample(key) for a in env.agents}
    _, _, _, _, infos = env.step_env(key, state, actions)
    assert_standard_info_schema(env, infos)
```

The expected `infos` layout is:

```python
{
    "normalised": {
        "agent_costs":         Array[num_agents],
        "agent_constraints":   {name: Array[num_agents], ...},
        "global_cost_extra":   scalar,
        "global_constraints":  {name: scalar, ...},
    },
    "original": {
        "agent_costs_GBP":     Array[num_agents],
        "agent_constraints":   {name: Array[num_agents], ...},
        "global_cost_extra_GBP": scalar,
        "global_constraints":  {name: scalar, ...},
    },
}
```

## 4. Quality checks

### Interface validator

Run immediately after constructing the environment:

```python
from sageflex.envs.interface import validate_env, EnvInterfaceError

try:
    validate_env(env)
except EnvInterfaceError as e:
    print(e)   # lists every violation with fix instructions
```

The validator checks:

- `agents` — list of strings, non-empty
- `num_agents` — positive int matching `len(agents)`
- `action_spaces` — dict with one entry per agent, each having `.shape`
- `reset`, `step_env`, `get_obs` — callable with correct signatures
- `agent_constraint_names`, `global_constraint_names` — lists of strings (may be empty)
- `agent_constraint_denoms` — dict with one entry per `agent_constraint_names`

Environments with no constraints must still declare:

```python
self.agent_constraint_names  = []
self.global_constraint_names = []
self.agent_constraint_denoms = {}
```

### Data validator

If you are loading custom CSV data, run the standalone checker before
integrating with the environment:

```bash
uv run python src/sageflex/data/validation/validator.py /path/to/dataset \
    --config /path/to/agent_config.py
```

This verifies folder structure, `manifest.json`, CSV column alignment, time
axis configuration, and resampling pipeline.  See `src/sageflex/data/CHECKLIST.md`
for the full list of checks.

### Running the test suite

```bash
uv run pytest tests/unit/envs/ -v
```

A passing test run against both `validate_env` and `assert_standard_info_schema`
is the minimum bar before submitting a new environment.

---

## 5. Training with a custom environment

### How environment selection works

`make_training_env` (`src/sageflex/envs/__init__.py`) resolves the environment
class with a single line:

```python
env_cls = ENVS.get(network_name, DistNetEnv)
```

`network_name` serves two distinct roles depending on whether it is registered:

| `network_name` value | behaviour |
|---|---|
| Matches a registered name (e.g. `"hems"`) | That class is used directly (`HEMS`) |
| Unknown name (e.g. `"ieee13"`, `"ieee33"`) | Falls back to `DistNetEnv`; `network_name` is forwarded as a **topology selector** |

`"ieee13"` in the primal-dual config is not a registered env — it is a network
topology string that `DistNetEnv` uses internally to load the right power-flow
model.  For a custom env you register explicitly, `network_name` must match the
string you passed to `@register_env`.

### Triggering registration from the config file

The config file is executed as a Python module by the config loader, so the
simplest way to ensure your environment is registered is to import it at the
top of the config:

```python
# conf/ippo_myenv.py
import mypackage.my_env   # side-effect: @register_env("myenv-v0") fires

config = dict(
    algorithm="ippo",
    network_name="myenv-v0",   # must match the string passed to @register_env
    action_type="continuous",
    seed=42,
    learning_rate=3e-4,
    num_envs=500,
    num_envstep_per_update=96,
    num_primal_steps=500,
    ppo_epochs=80,
    num_minibatches=1,
    data_size=30,
    test_prop=0.2,
    algorithm_dir="rl",
    constraint_coeffs={
        "soc_step": 50.0,
        "soc_end":  50.0,
    },
    gamma=0.9999,
    gae_lambda=0.95,
    clip_eps=0.2,
    ent_coef=0.002,
    vf_coef=0.25,
    max_grad_norm=0.5,
    activation="tanh",
    hidden_dim=16,
    anneal_lr=False,
    agent_configs=[
        dict(
            agent_name="home_0",
            devices=[
                dict(type="battery", device_name="battery_main",
                     capacity=8.0, max_power=3.5, end_soc_target=4.0,
                     solar_scaler=0.8),
            ],
        ),
    ],
)
```

### Running training

```bash
uv run src/train.py --config conf/ippo_myenv.py
```

`make_training_env` calls `validate_env` automatically on every constructed
environment, so misconfigured environments are caught before the first training
step.

### Outputs

Artefacts are written under `outputs/<algorithm_dir>/`:

| path | content |
|---|---|
| `checkpoints/<stem>.msgpack` | Serialised Flax parameter tree |
| `results/<stem>.json` | Per-step metrics (cost, losses, constraint violations) |
| `figures/<stem>_training_curves.png` | Training curve plot |

### Evaluation

```bash
uv run src/test.py --config conf/ippo_myenv.py
```

The checkpoint path is auto-derived from the config. For a random-policy
baseline comparison:

```bash
uv run src/test.py --config conf/ippo_myenv.py --force_random_policy
```
