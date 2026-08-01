# Custom Algorithms

This guide walks through the steps needed to add a new training algorithm to
SAGEflex: defining the trainer class, wiring it into the config system, and
running training and evaluation.

## 1. Define the trainer

Each algorithm lives in its own module under `src/sageflex/algorithms/`.
Three exports are required: a `TRAINER_NAME` string constant, a `TrainingConfig`
dataclass, and a trainer class.

```python
# src/sageflex/algorithms/my_algorithm.py
from dataclasses import dataclass

import jax.numpy as jnp

from sageflex import make_env
from sageflex.algorithms.config import BaseTrainingConfig

TRAINER_NAME = "my_algorithm"


@dataclass
class TrainingConfig(BaseTrainingConfig):
    algorithm: str = TRAINER_NAME

    # Algorithm-specific hyperparameters with defaults:
    network_name: str = "hems"  # default environment to use with this algorithm
    num_envstep_per_update: int = 96
    num_primal_steps: int = 10
    hidden_dim: int = 64


class MyAlgorithmTrainer:
    def __init__(self, config: TrainingConfig):
        if config.algorithm != TRAINER_NAME:
            raise ValueError(
                f"MyAlgorithmTrainer expects algorithm={TRAINER_NAME!r}, "
                f"got {config.algorithm!r}."
            )
        if config.episode_provider is None:
            raise ValueError("config.episode_provider must be set before training.")
        self.config = config
        config.episode_provider.set_split("train")
        self.episode_iterator = iter(config.episode_provider)
        self.env = make_env(config, mode="train")
        # Initialise networks, optimisers, etc.

    def train(self) -> tuple[object, dict]:
        """Run training and return (params, history).

        Returns
        -------
        params
            Flax parameter tree — passed directly to ``save_model``.
        history
            Dict mapping metric name → 1-D array of length
            ``num_primal_steps``.
            Standard keys: ``"cost"``, ``"actor_loss"``, ``"critic_loss"``,
            ``"entropy"``.  Add one entry per constraint name as
            ``f"vio_{constraint_name}"``.
        """
        history = {"cost": [], "actor_loss": []}
        params = None  # replace with actual training loop

        # Each leaf is float32 with shape (B, P_group, T).
        episode_batch = next(self.episode_iterator)
        # ... training loop using episode_batch ...

        return params, {k: jnp.asarray(v) for k, v in history.items()}
```

`BaseTrainingConfig` provides all shared fields (learning rate, PPO
hyperparameters, `agent_configs`, compact profile data, data split, etc.) — see
`src/sageflex/algorithms/config.py` for the full list.

The runner constructs one `GrainEpisodeProvider`, assigns it to
`config.episode_provider`, and only then constructs the trainer. A custom
trainer must consume that provider through `make_env`; it must not open CSV
files or build a second provider.

Grain batches are nested as `batch[group][signal]`. Every leaf is `float32`
with shape `(B, P_group, T)`. Groups come from the selected agent and device
`ProfileSchema` values; profile-free device types add no group.
Static target-to-source mappings stay outside the batch. Pass explicit current
and next timestep slices to the environment; do not put full histories in
environment state.

---

## 2. Register in the config loader

`src/sageflex/utils/config_loader.py` dispatches `load_config` by algorithm
name.  Add an import and a new branch:

```python
# config_loader.py — imports section
from sageflex.algorithms.my_algorithm import (
    TRAINER_NAME as MY_ALGORITHM_TRAINER_NAME,
    TrainingConfig as MyAlgorithmTrainingConfig,
)

# config_loader.py — load_config function
def load_config(config_path: str):
    raw_config = _load_raw_config(config_path)
    algorithm = _normalize_algorithm_name(raw_config.get("algorithm", ""))
    if algorithm == PRIMAL_DUAL_TRAINER_NAME:
        return _populate_dataclass(PrimalDualTrainingConfig, raw_config)
    if algorithm == IPPO_TRAINER_NAME:
        return _populate_dataclass(IPPOTrainingConfig, raw_config)
    if algorithm == MY_ALGORITHM_TRAINER_NAME:                         # new
        return _populate_dataclass(MyAlgorithmTrainingConfig, raw_config)  # new
    raise ValueError(...)
```

---

## 3. Register with the shared training implementation

Both `sageflex train` and the temporary `src/train.py` wrapper call
`sageflex.experiments.training.run_training`. Add the trainer import and branch
there; do not add logic to either CLI surface:

```python
# sageflex/experiments/training.py — imports section
from sageflex.algorithms.my_algorithm import (
    MyAlgorithmTrainer,
    TRAINER_NAME as MY_ALGORITHM_TRAINER_NAME,
)

# run_training() trainer selection
if config.algorithm == PRIMAL_DUAL_TRAINER_NAME:
    trainer = PrimalDualTrainer(config)
    constraint_weights = get_active_constraint_weights(config)
    policy_variant = config.policy_variant
elif config.algorithm == IPPO_TRAINER_NAME:
    trainer = IPPOTrainer(config)
    constraint_weights = dict(getattr(config, "constraint_coeffs", {}))
    policy_variant = None
elif config.algorithm == MY_ALGORITHM_TRAINER_NAME:                    # new
    trainer = MyAlgorithmTrainer(config)                               # new
    constraint_weights = dict(getattr(config, "constraint_coeffs", {}))  # new
    policy_variant = None                                              # new
else:
    raise ValueError(...)
```

## 4. Register with the shared evaluation implementation

Both `sageflex evaluate` and the temporary `src/test.py` wrapper call
`sageflex.experiments.evaluation.run_evaluation`. Its algorithm-specific
sections build the checkpoint-compatible model and apply that model inside
`action_fn`:

```python
# sageflex/experiments/evaluation.py — imports section
from sageflex.algorithms.my_algorithm import (
    TRAINER_NAME as MY_ALGORITHM_TRAINER_NAME,
    MyAlgorithmTrainer,
    # import your policy network class and any helpers
)

# run_evaluation() model instantiation
if config.algorithm == PRIMAL_DUAL_TRAINER_NAME:
    ...
elif config.algorithm == IPPO_TRAINER_NAME:
    ...
elif config.algorithm == MY_ALGORITHM_TRAINER_NAME:                    # new
    model = MyPolicyNetwork(...)
    run_tag = build_run_tag(
        config.network_name,
        num_agents,
        dict(getattr(config, "constraint_coeffs", {})),
    )
    params_template = model.init(jax.random.PRNGKey(0), dummy_obs)

# checkpoint parameter-template initialisation
if config.algorithm == MY_ALGORITHM_TRAINER_NAME:
    params_template = ...  # initialise with correct shapes

# inside action_fn
elif config.algorithm == MY_ALGORITHM_TRAINER_NAME:
    action_means = model.apply(params, obs_stack)
    actions = jnp.clip(action_means, -1.0, 1.0)
```

This dispatcher is provisional. Before the roadmap's `AlgorithmEntry` phase,
adding an algorithm still requires coordinated changes to config loading,
training, and evaluation. The shared experiment modules at least keep those
changes out of the public CLI and its compatibility wrappers; they are not yet
a plugin registry.


## 5. Write a config file

Create a plain Python file under `conf/` that exposes a `config` dict.
The `algorithm` key must match `TRAINER_NAME` exactly.

```python
# conf/my_algorithm_hems.py
config = dict(
    algorithm="my_algorithm",
    env_name="hems",
    network_name="hems",
    action_type="continuous",
    seed=42,
    learning_rate=3e-4,
    episode_length=96,
    data_storage="auto",
    profile_data={
        "path": "src/sageflex/data/envs/example_device_data",
        "shared": {
            "agent": True,
            "demand": True,
            "solar": True,
        },
    },
    episodes_per_batch=8,
    num_envstep_per_update=96,
    num_primal_steps=10,
    hidden_dim=64,
    test_prop=0.25,
    algorithm_dir="rl",
    constraint_coeffs={
        "soc_step": 50.0,
        "soc_end":  50.0,
        "substation": 50.0,
    },
    gamma=0.9999,
    gae_lambda=0.95,
    clip_eps=0.2,
    ent_coef=0.002,
    vf_coef=0.25,
    max_grad_norm=0.5,
    agent_configs=[
        dict(
            agent_name="home_0",
            devices=[
                dict(type="battery", device_name="battery_main",
                     capacity=8.0, max_power=3.5, end_soc_target=4.0),
                dict(type="demand", device_name="demand_main",
                     peak_power_kW=4.0),
                dict(type="solar", device_name="solar_main",
                     peak_power_kW=3.0),
            ],
        ),
    ],
)
```

The config loader rejects unknown keys. Helper variables may live in the Python
module outside the `config` dictionary.

Once all three provisional dispatch points support the algorithm, the public
commands are the same as for built-ins:

```bash
sageflex train conf/my_algorithm_hems.py
sageflex evaluate conf/my_algorithm_hems.py \
  --model outputs/rl/checkpoints/<stem>.msgpack
```

The number of available episodes comes from the aligned CSV timeline divided
by `episode_length`; there is no separate dataset-size field. `profile_data`
selects one manifest-backed dataset and declares sharing for the agent schema
plus every configured profile-backed device schema. A device type without a
`ProfileSchema` adds no dataset group. See
[Training](training.md) for the complete compact Grain contract.


## 6. Tests

Place tests under `tests/unit/algorithms/`.  A minimal suite covers three
areas.

### Config loading

```python
# tests/unit/algorithms/test_my_algorithm.py
from sageflex import load_config
from sageflex.algorithms.my_algorithm import TRAINER_NAME, TrainingConfig

def test_load_config(tmp_path):
    cfg_file = tmp_path / "conf.py"
    cfg_file.write_text(
        """
config = dict(
    algorithm="my_algorithm",
    env_name="hems",
    network_name="hems",
    episode_length=96,
    episodes_per_batch=1,
    profile_data={
        "path": "src/sageflex/data/envs/example_device_data",
        "shared": {
            "agent": True,
            "demand": True,
            "solar": True,
        },
    },
    agent_configs=[
        {
            "agent_name": "home_0",
            "devices": [
                {
                    "type": "battery",
                    "device_name": "battery_main",
                    "capacity": 8.0,
                    "max_power": 3.5,
                    "end_soc_target": 4.0,
                },
                {
                    "type": "demand",
                    "device_name": "demand_main",
                    "peak_power_kW": 4.0,
                },
                {
                    "type": "solar",
                    "device_name": "solar_main",
                    "peak_power_kW": 3.0,
                },
            ],
        },
    ],
)
"""
    )
    config = load_config(str(cfg_file))
    assert isinstance(config, TrainingConfig)
    assert config.algorithm == TRAINER_NAME
```

### Trainer construction

Build the provider with `purpose="training"`. It exposes train and validation
episodes but rejects test access; held-out evaluation must build a separate
`purpose="evaluation"` provider.

```python
from sageflex.algorithms.my_algorithm import MyAlgorithmTrainer, TrainingConfig
from sageflex.data.runner_support import build_episode_provider
from sageflex.envs.device_catalog import build_profile_requirements

AGENT_CONFIGS = [
    dict(agent_name="home_0", devices=[
        dict(type="battery", device_name="b", capacity=8.0, max_power=3.5,
             end_soc_target=4.0),
        dict(type="demand", device_name="demand", peak_power_kW=4.0),
        dict(type="solar", device_name="solar", peak_power_kW=3.0),
    ])
]

PROFILE_DATA = {
    "path": "src/sageflex/data/envs/example_device_data",
    "shared": {
        "agent": True,
        "demand": True,
        "solar": True,
    },
}


def make_test_config(num_primal_steps):
    config = TrainingConfig(
        agent_configs=AGENT_CONFIGS,
        profile_data=PROFILE_DATA,
        episode_length=96,
        episodes_per_batch=1,
        num_envstep_per_update=96,
        num_primal_steps=num_primal_steps,
        test_prop=0.25,
    )
    config.episode_provider = build_episode_provider(
        agent_configs=config.agent_configs,
        profile_requirements=build_profile_requirements(config.agent_configs),
        profile_data=config.profile_data,
        episode_length=config.episode_length,
        episodes_per_batch=config.episodes_per_batch,
        test_prop=config.test_prop,
        validation_prop=config.validation_prop,
        seed=config.seed,
        purpose="training",
        data_storage=config.data_storage,
    )
    return config


def test_trainer_builds():
    config = make_test_config(num_primal_steps=1)
    trainer = MyAlgorithmTrainer(config)
    assert trainer.env is not None
    config.episode_provider.close()
```

### Train returns expected shapes

```python
def test_train_returns_params_and_history():
    config = make_test_config(num_primal_steps=2)
    trainer = MyAlgorithmTrainer(config)
    params, history = trainer.train()
    assert params is not None
    assert "cost" in history
    assert len(history["cost"]) == 2
    config.episode_provider.close()
```

### Numeric tests for custom utilities

If your algorithm introduces its own mathematical utilities — a custom advantage
estimator, reward shaping function, or learning rate schedule — test them
against hand-computed expected values on a short, concrete input.  This catches
sign errors and off-by-one bugs that integration tests miss.

The pattern: pick the smallest input where you can derive the expected output by
hand, write the derivation as a comment, then assert with `np.testing.assert_allclose`.

```python
import math
import numpy as np
import jax.numpy as jnp
import pytest

def test_my_advantage_fn_hand_computed():
    # For r=[1,1], V=[0.5,0.5], TimeStep.discount=[1,0], gamma=0.9:
    #   t=1: discount=0, so delta = 1 − 0.5 = 0.5
    #   t=0: discount=1, so delta = 1 + 0.9·0.5 − 0.5 = 0.95
    advantages = my_advantage_fn(
        rewards=jnp.array([1.0, 1.0]),
        values=jnp.array([0.5, 0.5]),
        discounts=jnp.array([1.0, 0.0]),
        gamma=0.9,
    )
    np.testing.assert_allclose(np.asarray(advantages), [0.95, 0.5], atol=1e-5)
```

Use `TimeStep.discount` for both task termination and horizon truncation. If a
compiled rollout keeps fixed-shape filler rows after early termination, carry a
separate boolean `valid` mask and exclude those rows from advantages and losses.

The built-in utilities (`gae`, `gaussian_log_prob`, `batchify`, etc.) are
already covered by `tests/unit/algorithms/test_util.py` — no need to re-test
them unless your algorithm changes their behaviour.
