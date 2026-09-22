from dataclasses import FrozenInstanceError, replace

import pytest

from sageflex.experiments.runtime import build_experiment
from sageflex.experiments.provenance import shape_document
from sageflex.envs import HEMS
from sageflex.utils.config_loader import load_config


CONFIG_PATH = "conf/hems/ippo_smoke_2node.py"


class _ProjectHEMS(HEMS):
    pass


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
        assert runtime.environment.episode_provider is runtime.episode_provider
        assert runtime.episode_provider.allowed_splits == frozenset(
            {"train", "validation"}
        )

    with pytest.raises(RuntimeError, match="closed"):
        iter(runtime.episode_provider)


def test_evaluation_runtime_does_not_build_a_learner() -> None:
    config = load_config(CONFIG_PATH)

    with build_experiment(config, purpose="evaluation") as runtime:
        assert runtime.learner is None
        assert runtime.environment.episode_provider is runtime.episode_provider
        assert runtime.episode_provider.allowed_splits == frozenset({"train", "test"})


@pytest.mark.parametrize("failure", [ValueError("invalid environment"), KeyboardInterrupt()])
def test_failed_construction_closes_the_provider(monkeypatch, failure):
    providers = []

    def fail_construction(self, *, episode_provider, **kwargs):
        providers.append(episode_provider)
        raise failure

    monkeypatch.setattr(_ProjectHEMS, "__init__", fail_construction)
    config = replace(
        load_config(CONFIG_PATH), environment=_ProjectHEMS, data_storage="disk",
    )

    with pytest.raises(type(failure)) as caught:
        build_experiment(config, purpose="evaluation")

    assert caught.value is failure
    with pytest.raises(RuntimeError, match="closed"):
        iter(providers[0])


def test_runtime_resolves_profiles_and_constructs_the_selected_project_class():
    config = replace(
        load_config(CONFIG_PATH),
        environment=_ProjectHEMS,
    )

    with build_experiment(config, purpose="evaluation") as runtime:
        assert type(runtime.environment) is _ProjectHEMS
        assert runtime.episode_provider.profile_shapes.keys() == {
            "agent",
            "demand",
            "heat_pump",
            "solar",
        }


def test_training_shape_identity_is_stable_for_evaluation_batches() -> None:
    config = load_config(CONFIG_PATH)

    with build_experiment(config, purpose="training") as training_runtime:
        assert (
            training_runtime.episode_provider.num_parallel_envs
            == config.num_parallel_envs
        )
        training_shapes = shape_document(
            training_runtime.environment_metadata,
            training_runtime.environment,
            training_runtime.episode_provider,
            config.num_parallel_envs,
        )
        for group in training_shapes["episode_batch"].values():
            for signal in group.values():
                assert signal["shape"][0] == config.num_parallel_envs
    with build_experiment(config, purpose="evaluation") as evaluation_runtime:
        evaluation_shapes = shape_document(
            evaluation_runtime.environment_metadata,
            evaluation_runtime.environment,
            evaluation_runtime.episode_provider,
            config.num_parallel_envs,
        )
        assert evaluation_runtime.episode_provider.num_parallel_envs == 1

    assert evaluation_shapes == training_shapes


def test_runtime_rejects_unknown_purpose() -> None:
    config = load_config(CONFIG_PATH)

    with pytest.raises(ValueError, match="exactly 'training' or 'evaluation'"):
        build_experiment(config, purpose="benchmark")
