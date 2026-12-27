from dataclasses import replace
from pathlib import Path

import numpy as np

import pytest

from sageflex.data.providers import GrainEpisodeProvider
from sageflex.api import build_environment, build_experiment, build_episode_provider
from sageflex.algorithm_tools.provenance import shape_document
from sageflex.envs import HEMS
from sageflex.algorithm_tools.configuration import load_config


CONFIG_PATH = "tests/configs/hems/ippo_smoke_2node.py"


class _ProjectHEMS(HEMS):
    pass


def test_provider_only_construction_and_factory_preserve_batches(monkeypatch):
    import sageflex.api

    def forbidden_environment(*args, **kwargs):
        raise AssertionError("Provider construction must not build an environment")

    def provider_factory(config, **options):
        return build_episode_provider(replace(config, episode_provider_factory=None), **options)

    monkeypatch.setattr(sageflex.api, "build_environment", forbidden_environment)
    config = load_config(CONFIG_PATH)
    direct = build_episode_provider(config, purpose="training")
    custom = build_episode_provider(replace(config, episode_provider_factory=provider_factory),
                                    purpose="training", saved_split_episode_ids=direct.dataset_splits)
    try:
        assert custom.dataset_splits == direct.dataset_splits
        assert custom.allowed_splits == frozenset({"train", "validation"})
        for name, expected in direct.get_normalization_stats("train").items():
            np.testing.assert_array_equal(custom.get_normalization_stats("train")[name], expected)
        first = direct.batches(split="train", batch_size=2, seed=17, shuffle=True, repeat=True)
        next(first)
        restored = custom.restore_batches(first.snapshot())
        assert next(first).metadata == next(restored).metadata
    finally:
        direct.close()
        custom.close()


def test_numpy_counts_preserve_rollout_size_and_batch_memory():
    config = load_config(CONFIG_PATH)
    config.hours = 24
    config.steps_per_environment_per_update = np.int8(96)
    config.num_parallel_envs = np.int16(512)
    with build_experiment(config, purpose="training") as runtime:
        assert runtime.learner.steps_per_environment_per_update * runtime.config.num_parallel_envs == 49152
        expected_bytes = runtime.episode_provider.episode_batch_bytes
    with build_episode_provider(config, purpose="training") as training:
        assert training.episode_batch_bytes == expected_bytes > 0


def test_provider_does_not_reinterpret_data_or_restore_another_split():
    config = load_config(CONFIG_PATH)
    with build_episode_provider(config, purpose="training") as training:
        with pytest.raises(ValueError, match="interval_seconds=900"):
            build_environment(replace(config, dt=0.5), data_split="train", episode_provider=training)
        with pytest.raises(ValueError, match="same episode length"):
            build_environment(replace(config, hours=48), data_split="train", episode_provider=training)
        snapshot = training.batches(
            split="train", batch_size=1, seed=0, shuffle=False, repeat=True
        ).snapshot()
        with pytest.raises(ValueError, match="dataset split"):
            training.restore_batches(replace(snapshot, order=(len(snapshot.order),)))
        with pytest.raises(ValueError, match="chronological"):
            build_episode_provider(config, purpose="training", saved_split_episode_ids={
                "train": [0], "validation": [0],
            })
    config.dt = 0.5
    with pytest.raises(ValueError, match="interval_seconds=900"):
        build_episode_provider(config, purpose="training")


def test_experiments_take_independent_snapshots_of_editable_settings(tmp_path, monkeypatch):
    from sageflex.algorithms.ippo import IPPO
    from sageflex.examples import three_site_dispatch

    monkeypatch.chdir(tmp_path)
    config = three_site_dispatch(HEMS, IPPO, num_parallel_envs=4)
    config.hours = 12
    config.dt = 0.5
    assert config.episode_length == 24
    config.dt = 1.0
    config.steps_per_environment_per_update = 12
    with build_experiment(config, purpose="training") as first:
        config.learning_rate = 0.001
        config.agent_configs[0]["devices"][0]["capacity"] = 2000.0
        config.hours = 24
        with build_experiment(config, purpose="training") as second:
            assert first.environment.episode_length == first.config.episode_length == 12
            assert second.environment.episode_length == second.config.episode_length == 24
            assert first.config.learning_rate == 0.002
            assert second.config.learning_rate == 0.001
            assert first.environment.all_device_instances[0].battery_capacity == 1200.0
            assert second.environment.all_device_instances[0].battery_capacity == 2000.0
            assert first.config.agent_configs[0]["devices"][0]["capacity"] == 1200.0


def test_training_runtime_owns_provider_env_and_learner() -> None:
    config = load_config(CONFIG_PATH)

    with build_experiment(
        config,
        purpose="training",
        config_path=CONFIG_PATH,
    ) as runtime:
        assert runtime.config is not config
        assert runtime.config_path is not None
        assert runtime.learner is not None
        assert runtime.environment.episode_provider is runtime.episode_provider
        assert runtime.episode_provider.allowed_splits == frozenset(
            {"train", "validation"}
        )

    with pytest.raises(RuntimeError, match="closed"):
        iter(runtime.episode_provider)


def test_evaluation_runtime_does_not_build_a_learner() -> None:
    config = load_config(CONFIG_PATH)
    with pytest.raises(ValueError, match="data_path"):
        build_episode_provider(config, purpose="evaluation")

    with build_experiment(config, purpose="evaluation", data_path=config.data_path) as runtime:
        assert runtime.learner is None
        assert runtime.environment.episode_provider is runtime.episode_provider
        assert runtime.episode_provider.allowed_splits == frozenset({"test"})


def test_runtime_resolves_profiles_and_constructs_the_selected_project_class():
    config = replace(
        load_config(CONFIG_PATH),
        environment=_ProjectHEMS,
    )

    with build_experiment(config, purpose="evaluation", data_path=config.data_path) as runtime:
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
    with build_experiment(config, purpose="evaluation", data_path=config.data_path) as evaluation_runtime:
        evaluation_shapes = shape_document(
            evaluation_runtime.environment_metadata,
            evaluation_runtime.environment,
            evaluation_runtime.episode_provider,
            config.num_parallel_envs,
        )
        assert evaluation_runtime.episode_provider.num_parallel_envs == 1

    assert evaluation_shapes == training_shapes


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
        validation_fraction=0.0,
        seed=7,
        selection_strategy="final",
        validation_seeds=(),
        data_storage="memory",
    )
    with build_experiment(
        config,
        purpose="training",
        data_path=verified_profile_data,
    ) as runtime:
        provider = runtime.episode_provider
        assert isinstance(provider, GrainEpisodeProvider)
        assert provider.data_storage == "memory"
        assert provider.num_agents == 2
        assert provider.num_devices == 8
        assert [
            assignment["source_id"] for assignment in provider.data_assignments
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
            "source_indices" not in group_signals for group_signals in batch.values()
        )
