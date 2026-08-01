from dataclasses import FrozenInstanceError

import pytest

from sageflex.experiments.runtime import build_experiment
from sageflex.experiments.provenance import shape_document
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


def test_training_shape_identity_is_stable_for_evaluation_batches() -> None:
    config = load_config(CONFIG_PATH)

    with build_experiment(config, purpose="training") as training_runtime:
        assert (
            training_runtime.scenarios.episodes_per_batch
            == config.episodes_per_batch
        )
        training_shapes = shape_document(
            training_runtime.metadata,
            training_runtime.env,
            training_runtime.scenarios,
            config.episodes_per_batch,
        )
        for group in training_shapes["episode_batch"].values():
            for signal in group.values():
                assert signal["shape"][0] == config.episodes_per_batch
    with build_experiment(config, purpose="evaluation") as evaluation_runtime:
        evaluation_shapes = shape_document(
            evaluation_runtime.metadata,
            evaluation_runtime.env,
            evaluation_runtime.scenarios,
            config.episodes_per_batch,
        )
        assert evaluation_runtime.scenarios.episodes_per_batch == 1

    assert evaluation_shapes == training_shapes


def test_runtime_rejects_unknown_purpose() -> None:
    config = load_config(CONFIG_PATH)

    with pytest.raises(ValueError, match="exactly 'training' or 'evaluation'"):
        build_experiment(config, purpose="benchmark")
