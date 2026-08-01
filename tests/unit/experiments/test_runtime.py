from dataclasses import FrozenInstanceError

import pytest

from sageflex.experiments.runtime import build_experiment
from sageflex.utils.config_loader import load_config


CONFIG_PATH = "conf/ippo_hems_smoke_2node.py"


def test_loaded_config_is_immutable_experiment_intent() -> None:
    config = load_config(CONFIG_PATH)

    assert not hasattr(config, "episode_provider")
    with pytest.raises(FrozenInstanceError):
        config.seed = 99


def test_training_runtime_owns_provider_env_and_learner() -> None:
    config = load_config(CONFIG_PATH)

    with build_experiment(
        config,
        purpose="training",
        config_path=CONFIG_PATH,
    ) as runtime:
        assert runtime.resolved.config is config
        assert runtime.resolved.config_path is not None
        assert runtime.learner is not None
        assert runtime.env.episode_provider is runtime.scenarios
        assert runtime.scenarios.allowed_splits == frozenset(
            {"train", "validation"}
        )

    with pytest.raises(RuntimeError, match="closed"):
        iter(runtime.scenarios)


def test_evaluation_runtime_does_not_build_a_learner() -> None:
    config = load_config(CONFIG_PATH)

    with build_experiment(config, purpose="evaluation") as runtime:
        assert runtime.learner is None
        assert runtime.env.episode_provider is runtime.scenarios
        assert runtime.scenarios.allowed_splits == frozenset({"train", "test"})


def test_runtime_rejects_unknown_purpose() -> None:
    config = load_config(CONFIG_PATH)

    with pytest.raises(ValueError, match="exactly 'training' or 'evaluation'"):
        build_experiment(config, purpose="benchmark")
