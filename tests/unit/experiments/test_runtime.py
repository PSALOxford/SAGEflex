from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import numpy as np

import pytest

from sageflex.data.providers import GrainEpisodeProvider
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


def test_runtime_builds_compact_grain_profiles(
    verified_profile_data: Path,
) -> None:
    agent_configs = [
        {
            "agent_name": f"home_{index}",
            "devices": [
                {"type": "battery", "device_name": "battery"},
                {
                    "type": "demand",
                    "device_name": "demand",
                    "peak_power_kW": 4.0,
                },
                {
                    "type": "solar",
                    "device_name": "solar",
                    "peak_power_kW": 3.0,
                },
                {"type": "heat_pump", "device_name": "heat_pump"},
            ],
        }
        for index in range(2)
    ]

    config = replace(
        load_config(CONFIG_PATH),
        agent_configs=agent_configs,
        profile_assignments={
            "assignment": {
                "agents": "shared",
                "devices": {
                    "demand": "unique",
                    "solar": "shared",
                    "heat_pump": "shared",
                },
                "network": {},
            },
            "assignment_seed": 7,
        },
        hours=1,
        dt=0.25,
        steps_per_environment_per_update=4,
        num_parallel_envs=1,
        test_fraction=0.0,
        validation_fraction=0.0,
        seed=7,
        selection_strategy="final",
        validation_seeds=(),
        data_storage="memory",
    )
    with build_experiment(
        config, purpose="training", data_path=verified_profile_data,
    ) as runtime:
        provider = runtime.episode_provider
        assert isinstance(provider, GrainEpisodeProvider)
        assert provider.data_storage == "memory"
        assert provider.num_agents == 2
        assert provider.num_devices == 8
        assert [
            assignment["source_id"]
            for assignment in provider.data_assignments
        ] == [
            "octopus_agile_2025",
            "octopus_agile_2025",
            "clnr_home_00",
            "clnr_home_01",
            "oxford_pv_2023",
            "oxford_pv_2023",
            "oxford_weather_2023",
            "oxford_weather_2023",
        ]

        batch = next(iter(provider))
        assert set(batch) == {"agent", "demand", "solar", "heat_pump"}
        expected_shapes = {
            ("agent", "import_price"): (1, 1, 4),
            ("agent", "export_price"): (1, 1, 4),
            ("demand", "demand"): (1, 2, 4),
            ("solar", "solar"): (1, 1, 4),
            ("heat_pump", "outdoor_temp"): (1, 1, 4),
        }
        for (group_name, signal_name), expected_shape in expected_shapes.items():
            values = batch[group_name][signal_name]
            assert values.dtype == np.float32
            assert values.shape == expected_shape

        # Static target/source mappings do not enter the episode batch tree.
        assert all(
            "source_indices" not in group_signals
            for group_signals in batch.values()
        )
