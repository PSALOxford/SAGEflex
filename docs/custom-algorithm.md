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
from sageflex.algorithms.config import BaseTrainingConfig
from sageflex.envs import make_training_env

TRAINER_NAME = "my_algorithm"


@dataclass
class TrainingConfig(BaseTrainingConfig):
    algorithm: str = TRAINER_NAME

    # Algorithm-specific hyperparameters with defaults:
    network_name: str = "hems"  # default environment to use with this algorithm
    num_envs: int = 4
    num_steps: int = 500
    hidden_dim: int = 64


class MyAlgorithmTrainer:
    def __init__(self, config: TrainingConfig):
        if config.algorithm != TRAINER_NAME:
            raise ValueError(
                f"MyAlgorithmTrainer expects algorithm={TRAINER_NAME!r}, "
                f"got {config.algorithm!r}."
            )
        self.config = config
        self.env = make_training_env(config, mode="train")
        # Initialise networks, optimisers, etc.

    def train(self) -> tuple[object, dict]:
        """Run training and return (params, history).

        Returns
        -------
        params
            Flax parameter tree — passed directly to ``save_model``.
        history
            Dict mapping metric name → 1-D array of length ``num_steps``.
            Standard keys: ``"cost"``, ``"actor_loss"``, ``"critic_loss"``,
            ``"entropy"``.  Add one entry per constraint name as
            ``f"vio_{constraint_name}"``.
        """
        history = {"cost": [], "actor_loss": []}
        params = None  # replace with actual training loop

        # ... training loop ...

        return params, {k: jnp.asarray(v) for k, v in history.items()}
```

`BaseTrainingConfig` provides all shared fields (learning rate, PPO
hyperparameters, `agent_configs`, data split, etc.) — see
`src/sageflex/algorithms/config.py` for the full list.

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

## 3. Register in train.py

`src/train.py` selects the trainer in an if/elif chain after calling
`load_config`.  Add an import and a new branch:

```python
# train.py — imports section
from sageflex.algorithms.my_algorithm import (
    MyAlgorithmTrainer,
    TRAINER_NAME as MY_ALGORITHM_TRAINER_NAME,
)

# train.py — main() trainer selection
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

## 4. Register in test.py

`src/test.py` has two algorithm-specific sections: one that builds the model
architecture (to match the checkpoint shape) and one inside `action_fn` that
calls the model at inference time.

```python
# test.py — imports section
from sageflex.algorithms.my_algorithm import (
    TRAINER_NAME as MY_ALGORITHM_TRAINER_NAME,
    MyAlgorithmTrainer,
    # import your policy network class and any helpers
)

# test.py — model instantiation section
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

# test.py — params template initialisation
if config.algorithm == MY_ALGORITHM_TRAINER_NAME:
    params_template = ...  # initialise with correct shapes

# test.py — inside action_fn
elif config.algorithm == MY_ALGORITHM_TRAINER_NAME:
    action_means = model.apply(params, obs_stack)
    actions = jnp.clip(action_means, -1.0, 1.0)
```


## 5. Write a config file

Create a plain Python file under `conf/` that exposes a `config` dict.
The `algorithm` key must match `TRAINER_NAME` exactly.

```python
# conf/my_algorithm_hems.py
config = dict(
    algorithm="my_algorithm",
    network_name="hems",
    action_type="continuous",
    seed=42,
    learning_rate=3e-4,
    num_envs=500,
    num_steps=500,
    hidden_dim=64,
    data_size=30,
    test_prop=0.2,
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
                     capacity=8.0, max_power=3.5, end_soc_target=4.0,
                     solar_scaler=0.8),
            ],
        ),
    ],
)
```

Unknown keys in the dict are silently ignored by the config loader, so helper
variables can sit alongside `config` in the same file.


## 7. Tests

Place tests under `tests/unit/algorithms/`.  A minimal suite covers three
areas.

### Config loading

```python
# tests/unit/algorithms/test_my_algorithm.py
from sageflex.utils.config_loader import load_config
from sageflex.algorithms.my_algorithm import TRAINER_NAME, TrainingConfig

def test_load_config(tmp_path):
    cfg_file = tmp_path / "conf.py"
    cfg_file.write_text(
        "config = dict(algorithm='my_algorithm', agent_configs=[{'agent_name': 'a', 'devices': []}])"
    )
    config = load_config(str(cfg_file))
    assert isinstance(config, TrainingConfig)
    assert config.algorithm == TRAINER_NAME
```

### Trainer construction

```python
from sageflex.algorithms.my_algorithm import MyAlgorithmTrainer, TrainingConfig

AGENT_CONFIGS = [
    dict(agent_name="home_0", devices=[
        dict(type="battery", device_name="b", capacity=8.0, max_power=3.5,
             end_soc_target=4.0, solar_scaler=1.0),
    ])
]

def test_trainer_builds():
    config = TrainingConfig(agent_configs=AGENT_CONFIGS, data_size=5, num_steps=1)
    trainer = MyAlgorithmTrainer(config)
    assert trainer.env is not None
```

### Train returns expected shapes

```python
def test_train_returns_params_and_history():
    config = TrainingConfig(agent_configs=AGENT_CONFIGS, data_size=5, num_steps=2)
    trainer = MyAlgorithmTrainer(config)
    params, history = trainer.train()
    assert params is not None
    assert "cost" in history
    assert len(history["cost"]) == 2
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
    # For a 2-step episode with r=[1,1], V=[0.5,0.5], done=[0,1], gamma=0.9:
    #   t=1 (done=1): delta = 1 − 0.5 = 0.5
    #   t=0 (done=0): delta = 1 + 0.9·0.5 − 0.5 = 0.95
    advantages = my_advantage_fn(
        rewards=jnp.array([1.0, 1.0]),
        values=jnp.array([0.5, 0.5]),
        dones=jnp.array([0.0, 1.0]),
        gamma=0.9,
    )
    np.testing.assert_allclose(np.asarray(advantages), [0.95, 0.5], atol=1e-5)
```

The built-in utilities (`gae`, `gaussian_log_prob`, `batchify`, etc.) are
already covered by `tests/unit/algorithms/test_util.py` — no need to re-test
them unless your algorithm changes their behaviour.
