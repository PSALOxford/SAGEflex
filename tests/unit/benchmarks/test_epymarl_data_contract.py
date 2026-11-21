import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

BENCHMARK_DIR = Path(__file__).resolve().parents[3] / "benchmarks" / "epymarl"
sys.path.insert(0, str(BENCHMARK_DIR))

import compare
import plot_ieee13_n5
import run_benchmark
import run_epymarl
import scale_distnet
import data_protocol
from bench_envs import distnet_discrete_ep
from bench_envs import hems_discrete_ep
from bench_envs.hems_discrete_ep import (
    DEMAND_PEAK_POWER_KW,
    EPISODE_LENGTH,
    HEMSBatteryEnv,
    SOLAR_PEAK_POWER_KW,
    _load_all_profiles,
)
NUM_SHARED_EPISODES = 8
NUM_TRAIN_EPISODES = 4
SHARED_PROFILE_ID = 'profile_0'
from bench_envs.scaled_bat_ep import ScaledBatteryEnv
from fleet_configs import (
    BENCHMARK_CONSTRAINT_PENALTY,
    build_hems_environment_options,
)


@pytest.fixture(scope="module")
def canonical_data_dir() -> Path:
    return (
        Path(__file__).resolve().parents[3]
        / "src"
        / "sageflex"
        / "data"
        / "envs"
        / "example_device_data"
    )


@pytest.fixture(autouse=True)
def isolated_epymarl_environment_preflight(monkeypatch, canonical_data_dir) -> None:
    """Unit tests mock EPyMARL processes rather than installing its venv."""
    monkeypatch.setenv('SAGEFLEX_BENCHMARK_DATA', str(canonical_data_dir))
    monkeypatch.setattr(run_benchmark, 'configured_data_subpath', lambda: 'hems')
    monkeypatch.setattr(scale_distnet, 'configured_data_subpath', lambda: 'hems')
    monkeypatch.setattr(
        run_benchmark,
        "require_epymarl_environment",
        lambda: None,
    )
    monkeypatch.setattr(
        scale_distnet,
        "require_epymarl_environment",
        lambda: None,
    )


def _profile_0_signal(path: Path, id_column: str, value_column: str) -> np.ndarray:
    frame = pd.read_csv(path)
    values = (
        frame.loc[frame[id_column].astype(str) == SHARED_PROFILE_ID]
        .sort_values("time_idx")[value_column]
        .to_numpy(dtype=np.float32)
    )
    return values.reshape(NUM_SHARED_EPISODES, EPISODE_LENGTH)


def test_epymarl_profiles_match_canonical_shared_device_contract(
    canonical_data_dir: Path,
) -> None:
    import_price, export_price, solar, demand, outdoor_temp = _load_all_profiles(
        canonical_data_dir, n_agents=5
    )
    arrays = (import_price, export_price, solar, demand, outdoor_temp)
    assert all(array.shape == (8, 5, 96) for array in arrays)
    assert all(array.dtype == np.float32 for array in arrays)

    expected_demand = _profile_0_signal(
        canonical_data_dir / "demand.csv", "device_id", "demand__unitless"
    )
    expected_solar = _profile_0_signal(
        canonical_data_dir / "solar.csv", "device_id", "solar__unitless"
    )
    np.testing.assert_allclose(demand[:, 0, :], expected_demand * DEMAND_PEAK_POWER_KW)
    np.testing.assert_allclose(solar[:, 0, :], expected_solar * SOLAR_PEAK_POWER_KW)
    np.testing.assert_array_equal(
        demand, np.broadcast_to(demand[:, :1, :], demand.shape)
    )
    np.testing.assert_array_equal(solar, np.broadcast_to(solar[:, :1, :], solar.shape))
    np.testing.assert_array_equal(
        import_price,
        np.broadcast_to(import_price[:, :1, :], import_price.shape),
    )
    np.testing.assert_array_equal(
        export_price,
        np.broadcast_to(export_price[:, :1, :], export_price.shape),
    )
    np.testing.assert_array_equal(outdoor_temp, np.zeros_like(outdoor_temp))


@pytest.mark.parametrize('fleet', ['hems', 'distnet'])
def test_epymarl_and_sageflex_fit_the_same_verified_training_rows(verified_profile_data, fleet):
    import jax
    from sageflex import build_experiment
    from sageflex.algorithm_tools.rollout import slice_episode_step
    config = (run_benchmark._sageflex_config(3, 1, None, 'hems') if fleet == 'hems'
              else scale_distnet._sageflex_config(3, 1, 2, 96))
    with build_experiment(config, purpose='evaluation', data_path=str(verified_profile_data)) as runtime:
        provider = runtime.episode_provider
        ep = (HEMSBatteryEnv(data_dir=str(verified_profile_data), mode='train', perturb_init=False)
              if fleet == 'hems' else distnet_discrete_ep.DistNetBatteryEnv(
                  data_dir=str(verified_profile_data), n_agents=3, mode='train'))
        ep.perturb_init = False
        np.testing.assert_array_equal(ep._source_episode_ids, provider.get_split_episode_ids('train'))
        stats = provider.get_normalization_stats('train')
        np.testing.assert_allclose(stats['net_demand_min'], ep._nd_min, rtol=1e-6)
        np.testing.assert_allclose(stats['net_demand_max'], ep._nd_max, rtol=1e-6)
        np.testing.assert_allclose(stats['import_price_min'], ep._imp_min, rtol=1e-6)
        np.testing.assert_allclose(stats['import_price_max'], ep._imp_max, rtol=1e-6)
        for index in range(len(ep._source_episode_ids)):
            profiles = provider.get_episode(split='train', index=index).profiles
            np.testing.assert_array_equal(profiles['agent']['import_price'][0], ep.import_price[index, 0])
            np.testing.assert_allclose(profiles['demand']['demand'][0] * 4., ep.demand[index, 0])
            np.testing.assert_allclose(profiles['solar']['solar'][0] * 3., ep.solar[index, 0])
            if fleet == 'distnet':
                np.testing.assert_array_equal(profiles['distribution_demand']['demand'][0],
                                              ep.fixed_demand[index])
        observations, _ = ep.reset(seed=0)
        episode = provider.get_episode(split='train', index=ep._episode_idx)
        env = runtime.environment
        _, time_step = env.reset_env(
            jax.random.PRNGKey(0), slice_episode_step(episode.profiles, 0),
            env.initial_state_arrays(use_random_perturbation=False),
        )
        np.testing.assert_allclose(
            np.asarray(time_step.observations).reshape(3, -1), observations,
            rtol=1e-6, atol=1e-7,
        )


def test_epymarl_observations_keep_epsilon_for_small_nonzero_ranges(canonical_data_dir):
    env = HEMSBatteryEnv(data_dir=str(canonical_data_dir), perturb_init=False)
    env.reset(seed=0)
    epsilon = np.float32(1e-5)
    env._imp_min = env._exp_min = env._tmp_min = np.float32(0.)
    env._imp_max = env._exp_max = env._tmp_max = epsilon
    env._nd_min = np.zeros(env.n_agents, dtype=np.float32)
    env._nd_max = np.full(env.n_agents, epsilon, dtype=np.float32)
    for profiles in (env._ep_imp, env._ep_exp, env._ep_temp, env._ep_demand):
        profiles[:, 0] = epsilon
    env._ep_solar[:, 0] = 0.
    np.testing.assert_allclose(np.asarray(env.get_obs())[:, 2:6], .5, rtol=1e-7)


def test_epymarl_reads_manifest_aliases_literal_ids_and_offset_clock(tmp_path, canonical_data_dir):
    manifest = json.loads((canonical_data_dir / 'manifest.json').read_text())
    manifest['time_axis'].update(column='sample', step=15)
    for filename in {group['file'] for group in manifest['groups'].values()}:
        frame = pd.read_csv(canonical_data_dir / filename, keep_default_na=False)
        id_column = 'agent_id' if filename == 'agent.csv' else 'device_id'
        frame[id_column] = frame[id_column].replace({'profile_0': '001', 'profile_1': 'NA'})
        frame['sample'] = 100 + frame.pop('time_idx') * 15
        frame.to_csv(tmp_path / ('alias-' + filename), index=False)
    for group in manifest['groups'].values():
        group['file'] = 'alias-' + group['file']
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest))
    protocol = data_protocol.data_protocol(str(tmp_path))
    assert protocol['splits'] == {'train': [0, 1, 2, 3], 'validation': [4, 5], 'test': [6, 7]}
    assert set(protocol['source_ids'].values()) == {'001'}
    original = _load_all_profiles(canonical_data_dir, 3)
    actual = _load_all_profiles(tmp_path, 3)
    for expected, observed in zip(original, actual, strict=True):
        np.testing.assert_array_equal(observed, expected)


def test_epymarl_train_and_test_use_disjoint_sageflex_episode_ids(
    canonical_data_dir: Path,
) -> None:
    train_env = HEMSBatteryEnv(
        data_dir=str(canonical_data_dir), mode="train", perturb_init=False
    )
    test_env = HEMSBatteryEnv(
        data_dir=str(canonical_data_dir), mode="test", perturb_init=False
    )

    expected_ids = np.arange(NUM_SHARED_EPISODES, dtype=np.int32)
    np.testing.assert_array_equal(
        train_env._source_episode_ids, expected_ids[:NUM_TRAIN_EPISODES]
    )
    np.testing.assert_array_equal(
        test_env._source_episode_ids, expected_ids[-2:]
    )
    assert train_env._n_episodes == 4
    assert test_env._n_episodes == 2
    assert set(train_env._source_episode_ids).isdisjoint(test_env._source_episode_ids)
    validation_env = HEMSBatteryEnv(data_dir=str(canonical_data_dir), mode='validation')
    np.testing.assert_array_equal(validation_env._source_episode_ids, [4, 5])
    assert set(train_env._source_episode_ids) | set(test_env._source_episode_ids) | set(validation_env._source_episode_ids) == set(range(NUM_SHARED_EPISODES))


def test_scaled_epymarl_env_keeps_passive_peaks_independent_of_batteries(
    canonical_data_dir: Path,
) -> None:
    env = ScaledBatteryEnv(
        n_agents=30,
        data_dir=str(canonical_data_dir),
        mode="train",
    )
    assert env.demand.shape == (4, 30, 96)
    assert env.solar.shape == (4, 30, 96)
    np.testing.assert_allclose(env.demand[:, 0],
        _profile_0_signal(canonical_data_dir / 'demand.csv', 'device_id', 'demand__unitless')[:4] * 4.)
    np.testing.assert_allclose(env.solar[:, 0],
        _profile_0_signal(canonical_data_dir / 'solar.csv', 'device_id', 'solar__unitless')[:4] * 3.)


def test_distnet_epymarl_env_uses_the_same_passive_profile_contract(
    verified_profile_data: Path,
    monkeypatch,
) -> None:
    class FakeNetwork:
        def __init__(self):
            self.Y = np.eye(36, dtype=np.complex128)
            self.bus_df = pd.DataFrame(
                {
                    name: np.zeros(12, dtype=np.float64)
                    for name in ("Pa", "Pb", "Pc", "Qa", "Qb", "Qc")
                }
            )

    monkeypatch.setattr(distnet_discrete_ep, "_load_network_cls", lambda: FakeNetwork)
    env = distnet_discrete_ep.DistNetBatteryEnv(
        data_dir=str(verified_profile_data),
        n_agents=5,
        mode="test",
        capacity_scale=1.0,
    )
    assert env.demand.shape == (2, 5, 96)
    assert env.solar.shape == (2, 5, 96)
    assert float(env.demand.max()) <= 4.0
    assert float(env.solar.max()) <= 3.0
    env._v_local_pu.fill(1.03)
    observations, _ = env.reset()
    np.testing.assert_array_equal(np.asarray(observations)[:, 7], np.zeros(5))


def _epymarl_result() -> dict[str, np.ndarray]:
    env_steps_per_update = run_benchmark.N_ENVS * run_benchmark.N_STEPS
    return {
        "data_protocol_sha256": np.asarray([data_protocol.configured_protocol_hash()]),
        "n_agents": np.asarray([5]),
        "n_updates": np.asarray([7]),
        "n_envs": np.asarray([run_benchmark.N_ENVS]),
        "n_steps": np.asarray([run_benchmark.N_STEPS]),
        "ppo_epochs": np.asarray([run_benchmark.PPO_EPOCHS]),
        "total_time": np.asarray([1.0]),
        "env_steps_per_update": np.asarray([env_steps_per_update]),
        "status": np.asarray(["completed"]),
        "return_mean": np.zeros(7, dtype=np.float32),
        "return_mean_steps": (
            np.arange(1, 8, dtype=np.int64) * env_steps_per_update
        ),
        "data_pipeline": np.asarray([run_benchmark.EPYMARL_DATA_PIPELINE]),
        "fleet_contract": np.asarray(
            [run_benchmark.SAGEFLEX_FLEET_CONTRACT]
        ),
        "return_contract": np.asarray(
            [run_benchmark.BENCHMARK_RETURN_CONTRACT]
        ),
        "config_contract": np.asarray(
            [run_benchmark.BENCHMARK_CONFIG_CONTRACT]
        ),
        "seed": np.asarray([run_benchmark.SEED]),
        "hidden_dim": np.asarray([run_benchmark.HIDDEN_DIM]),
        "epymarl_config": np.asarray(["ippo_ns"]),
        "epymarl_q_nstep": np.asarray([run_benchmark.EPYMARL_Q_NSTEP]),
    }


def _sageflex_plot_result() -> dict[str, np.ndarray]:
    metric_names = (
        "episode_return_mean",
        "cost",
        "actor_loss",
        "critic_loss",
        "entropy",
        "ratio",
        "vio_soc_step",
        "vio_soc_end",
        "vio_voltage",
    )
    result = {
        "data_protocol_sha256": np.asarray([data_protocol.configured_protocol_hash()]),
        "n_agents": np.asarray([5]),
        "n_updates": np.asarray([7]),
        "n_envs": np.asarray([run_benchmark.N_ENVS]),
        "n_steps": np.asarray([run_benchmark.N_STEPS]),
        "ppo_epochs": np.asarray([run_benchmark.PPO_EPOCHS]),
        "env_steps_per_update": np.asarray(
            [run_benchmark.N_ENVS * run_benchmark.N_STEPS]
        ),
        "status": np.asarray(["completed"]),
        "total_time": np.asarray([3.0]),
        "process_overhead_time": np.asarray([0.5]),
        "train_only_time": np.asarray([1.5]),
        "jit_time": np.asarray([1.0]),
        "metric_names": np.asarray(metric_names),
        "data_pipeline": np.asarray([run_benchmark.SAGEFLEX_DATA_PIPELINE]),
        "timing_contract": np.asarray(
            [run_benchmark.SAGEFLEX_TIMING_CONTRACT]
        ),
        "fleet_contract": np.asarray([run_benchmark.SAGEFLEX_FLEET_CONTRACT]),
        "return_contract": np.asarray(
            [run_benchmark.BENCHMARK_RETURN_CONTRACT]
        ),
        "config_contract": np.asarray(
            [run_benchmark.BENCHMARK_CONFIG_CONTRACT]
        ),
        "seed": np.asarray([run_benchmark.SEED]),
        "hidden_dim": np.asarray([run_benchmark.HIDDEN_DIM]),
    }
    result.update(
        {
            metric_name: np.zeros(7, dtype=np.float32)
            for metric_name in metric_names
        }
    )
    return result


def test_plot_rejects_legacy_sageflex_result_format() -> None:
    current = _sageflex_plot_result()
    plot_ieee13_n5._validate_result(current, "SAGEflex")

    legacy = dict(current)
    del legacy["cost"]
    legacy["return_mean"] = np.zeros(7, dtype=np.float32)
    with pytest.raises(ValueError, match="missing fields.*cost"):
        plot_ieee13_n5._validate_result(legacy, "SAGEflex")

    incomplete = dict(current)
    incomplete["cost"] = np.zeros(6, dtype=np.float32)
    with pytest.raises(ValueError, match="must contain 7 finite numeric values"):
        plot_ieee13_n5._validate_result(incomplete, "SAGEflex")


def test_plot_pairs_only_results_from_the_same_data_protocol(tmp_path, monkeypatch):
    monkeypatch.setattr(plot_ieee13_n5, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(sys, "argv", ["plot_ieee13_n5", "--ep-tag", "ep", "--jax-tag", "jax"])
    np.savez(tmp_path / "ep.npz", **_epymarl_result())
    jax_result = _sageflex_plot_result()
    np.savez(tmp_path / "jax.npz", **jax_result)
    plot_ieee13_n5.main()
    assert (tmp_path / "ieee13_n5_comparison.png").is_file()

    jax_result["data_protocol_sha256"] = np.asarray(["a-different-dataset"])
    np.savez(tmp_path / "jax.npz", **jax_result)
    with pytest.raises(SystemExit) as error:
        plot_ieee13_n5.main()
    assert error.value.code == 2


def test_jax_return_uses_the_observed_learner_reward() -> None:
    result = _sageflex_plot_result()
    result["cost"] = np.zeros(7, dtype=np.float32)
    result["vio_soc_step"] = np.ones(7, dtype=np.float32)
    result["vio_soc_end"] = np.full(7, 2.0, dtype=np.float32)
    result["vio_voltage"] = np.full(7, 3.0, dtype=np.float32)

    result["episode_return_mean"] = np.linspace(-.8, -.2, 7, dtype=np.float32)
    np.testing.assert_allclose(
        plot_ieee13_n5._jax_return(result),
        result["episode_return_mean"] * plot_ieee13_n5.N_AGENTS,
    )
    assert "vio_network_failure" not in result
    plot_ieee13_n5._validate_result(result, "SAGEflex")


def test_epymarl_cache_requires_current_data_pipeline_identity() -> None:
    assert (
        run_benchmark.EPYMARL_DATA_PIPELINE
        == compare.EPYMARL_DATA_PIPELINE
        == scale_distnet.EPYMARL_DATA_PIPELINE
    )
    result = _epymarl_result()
    kwargs = dict(
        is_jax=False,
        n_agents=5,
        n_updates=7,
        epymarl_config="ippo_ns",
    )
    assert not run_benchmark._needs_rerun(result, **kwargs)

    old_result = dict(result)
    del old_result["data_pipeline"]
    assert run_benchmark._needs_rerun(old_result, **kwargs)

    wrong_result = dict(result)
    wrong_result["data_pipeline"] = np.asarray(["legacy_repeated_profiles"])
    assert run_benchmark._needs_rerun(wrong_result, **kwargs)

    for field in (
        "fleet_contract",
        "return_contract",
        "config_contract",
        "seed",
        "hidden_dim",
        "epymarl_q_nstep",
    ):
        incomplete = dict(result)
        del incomplete[field]
        assert run_benchmark._needs_rerun(incomplete, **kwargs)

    for field, value in (
        ("config_contract", "old_hyperparameters"),
        ("seed", run_benchmark.SEED + 1),
        ("hidden_dim", run_benchmark.HIDDEN_DIM * 2),
    ):
        incompatible = dict(result)
        incompatible[field] = np.asarray([value])
        assert run_benchmark._needs_rerun(incompatible, **kwargs)

    wrong_steps = dict(result)
    wrong_steps["return_mean_steps"] = np.arange(7, dtype=np.int64)
    assert run_benchmark._needs_rerun(wrong_steps, **kwargs)

    wrong_config = dict(result)
    wrong_config["epymarl_config"] = np.asarray(["ippo"])
    assert run_benchmark._needs_rerun(wrong_config, **kwargs)

    nonfinite_return = dict(result)
    nonfinite_return["return_mean"] = np.full(7, np.nan, dtype=np.float32)
    assert run_benchmark._needs_rerun(nonfinite_return, **kwargs)


def test_fresh_framework_results_both_enter_the_timing_summary(tmp_path, monkeypatch):
    ep = _epymarl_result()
    jax_result = _sageflex_plot_result()
    del ep["data_protocol_sha256"]
    del jax_result["data_protocol_sha256"]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_benchmark", "--data-path", "test"])
    monkeypatch.setattr(run_benchmark, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(run_benchmark, "configure_data", lambda *args: None)
    monkeypatch.setattr(run_benchmark, "SCALE_EXPERIMENTS", [
        (5, 7, "DistNetBattery-v0", None, "ippo_ns", "distnet"),
    ])
    monkeypatch.setattr(run_benchmark, "_run_epymarl", lambda *args: ep)
    monkeypatch.setattr(run_benchmark, "_run_sageflex_subprocess", lambda *args: jax_result)
    run_benchmark.main()
    summary = json.loads((tmp_path / "timing_summary.json").read_text())
    assert set(summary) == {"ep_ippo_n5", "jax_ippo_n5"}
    assert summary["ep_ippo_n5"]["total_time_s"] == 1.0
    assert summary["jax_ippo_n5"]["total_time_s"] == 3.0


def test_sageflex_cache_requires_complete_metrics_timing_and_contracts() -> None:
    assert (
        run_benchmark.SAGEFLEX_FLEET_CONTRACT
        == compare.SAGEFLEX_FLEET_CONTRACT
        == scale_distnet.SAGEFLEX_FLEET_CONTRACT
    )
    result = _sageflex_plot_result()
    kwargs = dict(
        is_jax=True,
        n_agents=5,
        n_updates=7,
        epymarl_config="ippo_ns",
    )
    assert not run_benchmark._needs_rerun(result, **kwargs)

    for field in (
        "fleet_contract",
        "return_contract",
        "config_contract",
        "seed",
        "hidden_dim",
        "process_overhead_time",
        "metric_names",
        "actor_loss",
    ):
        incomplete = dict(result)
        del incomplete[field]
        assert run_benchmark._needs_rerun(incomplete, **kwargs)

    for field, value in (
        ("config_contract", "old_hyperparameters"),
        ("seed", run_benchmark.SEED + 1),
        ("hidden_dim", run_benchmark.HIDDEN_DIM * 2),
    ):
        incompatible = dict(result)
        incompatible[field] = np.asarray([value])
        assert run_benchmark._needs_rerun(incompatible, **kwargs)

    inconsistent_timing = dict(result)
    inconsistent_timing["total_time"] = np.asarray([4.0])
    assert run_benchmark._needs_rerun(inconsistent_timing, **kwargs)

    nonfinite_metric = dict(result)
    nonfinite_metric["cost"] = np.full(7, np.nan, dtype=np.float32)
    assert run_benchmark._needs_rerun(nonfinite_metric, **kwargs)


def test_compare_cache_validates_the_full_framework_contract(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(compare, "RESULTS_DIR", tmp_path)

    np.savez(tmp_path / "ep.npz", **_epymarl_result())
    assert compare._matching_npz_exists(
        "ep",
        framework="epymarl",
        n_agents=5,
        n_updates=7,
        epymarl_config="ippo_ns",
    )

    np.savez(tmp_path / "jax.npz", **_sageflex_plot_result())
    assert compare._matching_npz_exists(
        "jax",
        framework="sageflex",
        n_agents=5,
        n_updates=7,
    )

    missing_return_metric = _sageflex_plot_result()
    missing_return_metric["metric_names"] = np.asarray(
        [
            name
            for name in missing_return_metric["metric_names"]
            if name != "episode_return_mean"
        ]
    )
    del missing_return_metric["episode_return_mean"]
    np.savez(tmp_path / "jax.npz", **missing_return_metric)
    assert not compare._matching_npz_exists(
        "jax",
        framework="sageflex",
        n_agents=5,
        n_updates=7,
    )

    stale_jax = _sageflex_plot_result()
    del stale_jax["process_overhead_time"]
    np.savez(tmp_path / "jax.npz", **stale_jax)
    assert not compare._matching_npz_exists(
        "jax",
        framework="sageflex",
        n_agents=5,
        n_updates=7,
    )

    unsafe_ep = _epymarl_result()
    unsafe_ep["legacy_object"] = np.asarray([object()], dtype=object)
    np.savez(tmp_path / "ep.npz", **unsafe_ep)
    assert not compare._matching_npz_exists(
        "ep",
        framework="epymarl",
        n_agents=5,
        n_updates=7,
        epymarl_config="ippo_ns",
    )


def test_all_benchmark_entry_points_reject_a_corrupt_npz(
    tmp_path: Path,
    monkeypatch,
) -> None:
    corrupt_path = tmp_path / "corrupt.npz"
    np.savez(corrupt_path, value=np.asarray([1], dtype=np.int32))
    complete_archive = corrupt_path.read_bytes()
    corrupt_path.write_bytes(complete_archive[: len(complete_archive) // 2])

    monkeypatch.setattr(run_benchmark, "RESULTS_DIR", tmp_path)
    assert run_benchmark._load_cache_candidate("corrupt") is None

    monkeypatch.setattr(compare, "RESULTS_DIR", tmp_path)
    assert not compare._matching_npz_exists(
        "corrupt",
        framework="epymarl",
        n_agents=5,
        n_updates=7,
        epymarl_config="ippo_ns",
    )

    monkeypatch.setattr(scale_distnet, "RESULTS_DIR", tmp_path)
    assert (
        scale_distnet._matching_npz(
            "corrupt",
            framework="EPyMARL",
            n_agents=5,
            n_updates=7,
            n_envs=scale_distnet.N_ENVS,
            n_steps=scale_distnet.N_STEPS,
            timeout_seconds=300.0,
        )
        is None
    )


def test_scaling_reuses_the_canonical_epymarl_command_builder() -> None:
    assert (
        scale_distnet.build_epymarl_command
        is run_benchmark.build_epymarl_command
    )
    command = run_benchmark.build_epymarl_command(
        "DistNetBattery-v0",
        n_updates=7,
        epymarl_config="ippo_ns",
    )
    assert "env_args.key=DistNetBattery-v0" in command
    assert f"seed={run_benchmark.SEED}" in command
    assert f"hidden_dim={run_benchmark.HIDDEN_DIM}" in command
    assert f"epochs={run_benchmark.PPO_EPOCHS}" in command


def test_sageflex_process_timing_is_finalized_by_the_parent_process() -> None:
    inner = _sageflex_plot_result()
    inner["status"] = np.asarray(["inner_complete"])
    del inner["total_time"]
    del inner["process_overhead_time"]

    completed = run_benchmark._apply_sageflex_process_timing(inner, 3.25)
    assert str(np.asarray(completed["status"]).flat[0]) == "completed"
    assert float(np.asarray(completed["total_time"]).flat[0]) == 3.25
    assert float(np.asarray(completed["process_overhead_time"]).flat[0]) == 0.75
    assert not run_benchmark._needs_rerun(
        completed,
        is_jax=True,
        n_agents=5,
        n_updates=7,
        epymarl_config="ippo_ns",
    )

    invalid = _sageflex_plot_result()
    invalid["status"] = np.asarray(["inner_complete"])
    with pytest.raises(ValueError, match="must contain JIT and training"):
        run_benchmark._apply_sageflex_process_timing(invalid, 2.0)


def test_sageflex_cache_requires_every_requested_cost_update(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(scale_distnet, "RESULTS_DIR", tmp_path)
    tag = "jax-completed"
    result = _sageflex_plot_result()
    completed_env_steps = (
        7 * scale_distnet.N_ENVS * scale_distnet.N_STEPS
    )
    process_env_steps_per_second = completed_env_steps / 3.0
    result.update(
        {
            "completed_env_steps": np.asarray([completed_env_steps]),
            "completed_updates": np.asarray([7]),
            "target_env_steps": np.asarray([completed_env_steps]),
            "capacity_scale": np.asarray(
                [scale_distnet._capacity_scale(5)]
            ),
            "env_steps_per_sec_process": np.asarray(
                [process_env_steps_per_second]
            ),
            "agent_steps_per_sec_process": np.asarray(
                [process_env_steps_per_second * 5]
            ),
        }
    )
    matcher_kwargs = dict(
        framework="SAGEflex",
        n_agents=5,
        n_updates=7,
        n_envs=scale_distnet.N_ENVS,
        n_steps=scale_distnet.N_STEPS,
        timeout_seconds=300.0,
    )

    np.savez(tmp_path / f"{tag}.npz", **result)
    assert scale_distnet._matching_npz(tag, **matcher_kwargs) is not None

    result["cost"] = np.zeros(6, dtype=np.float32)
    np.savez(tmp_path / f"{tag}.npz", **result)
    assert scale_distnet._matching_npz(tag, **matcher_kwargs) is None


def test_epymarl_runner_records_data_pipeline_on_failure(monkeypatch) -> None:
    monkeypatch.setattr(
        run_benchmark.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=1, stdout="", stderr="expected test failure"
        ),
    )
    result = run_benchmark._run_epymarl("HEMSBattery-v0", 3, 1, "ippo_ns")
    assert (
        str(np.asarray(result["data_pipeline"]).flat[0])
        == run_benchmark.EPYMARL_DATA_PIPELINE
    )
    assert str(np.asarray(result["status"]).flat[0]) == "failed"
    assert run_benchmark._needs_rerun(
        result,
        is_jax=False,
        n_agents=3,
        n_updates=1,
        epymarl_config="ippo_ns",
    )


def test_epymarl_runner_does_not_complete_with_nonfinite_returns(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        run_benchmark.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0,
            stdout="",
            stderr="",
        ),
    )
    monkeypatch.setattr(
        run_benchmark,
        "_find_latest_sacred_run",
        lambda *args, **kwargs: Path("fresh-run"),
    )
    monkeypatch.setattr(
        run_benchmark,
        "_parse_sacred_metrics",
        lambda _path: {
            "return_mean": np.asarray([np.nan]),
            "return_mean_steps": np.asarray(
                [run_benchmark.N_ENVS * run_benchmark.N_STEPS]
            ),
        },
    )

    result = run_benchmark._run_epymarl(
        "HEMSBattery-v0",
        n_agents=3,
        n_updates=1,
        epymarl_config="ippo_ns",
    )
    assert str(np.asarray(result["status"]).flat[0]) == "incomplete"
    assert run_benchmark._needs_rerun(
        result,
        is_jax=False,
        n_agents=3,
        n_updates=1,
        epymarl_config="ippo_ns",
    )


def test_distnet_agent_count_is_passed_to_epymarl_environment(monkeypatch) -> None:
    captured = {}

    def fake_run(*args, **kwargs):
        captured.update(kwargs["env"])
        return SimpleNamespace(returncode=1, stdout="", stderr="expected test failure")

    monkeypatch.setattr(run_benchmark.subprocess, "run", fake_run)
    run_benchmark._run_epymarl("DistNetBattery-v0", 9, 1, "ippo")
    assert captured["DISTNET_BATTERY_KWARGS_JSON"] == '{"n_agents": 9}'


def test_scaled_epymarl_runner_clears_shell_environment_overrides(
    monkeypatch,
) -> None:
    captured = {}

    def fake_run(*args, **kwargs):
        captured.update(kwargs["env"])
        return SimpleNamespace(
            returncode=1,
            stdout="",
            stderr="expected test failure",
        )

    monkeypatch.setenv(
        "HEMS_BATTERY_KWARGS_JSON",
        '{"mode": "test", "seed": 999}',
    )
    monkeypatch.setattr(run_benchmark.subprocess, "run", fake_run)
    run_benchmark._run_epymarl("ScaledBat30-v0", 30, 1, "ippo")

    assert captured["HEMS_BATTERY_KWARGS_JSON"] == "{}"


def test_epymarl_entrypoint_forces_the_canonical_dataset(monkeypatch) -> None:
    monkeypatch.setenv(
        "HEMS_BATTERY_KWARGS_JSON",
        '{"n_agents": 3, "data_dir": "/tmp/not-the-benchmark-data"}',
    )
    run_epymarl._merge_environment_options("HEMS_BATTERY_KWARGS_JSON")
    kwargs = json.loads(os.environ["HEMS_BATTERY_KWARGS_JSON"])
    assert kwargs == {"n_agents": 3, "data_dir": os.environ['SAGEFLEX_BENCHMARK_DATA']}


@pytest.mark.parametrize("n_agents", (5, 9))
def test_distnet_sageflex_fleet_matches_epymarl_battery_parameters(
    n_agents: int,
) -> None:
    run_configs = run_benchmark._build_agent_configs(n_agents, "distnet")
    scale_configs = scale_distnet.build_distnet_agent_configs(n_agents)
    assert run_configs == scale_configs

    epymarl_batteries = distnet_discrete_ep._scale_batteries(
        distnet_discrete_ep._tile_batteries(n_agents),
        distnet_discrete_ep._default_capacity_scale(n_agents),
    )
    for agent_config, epymarl_battery in zip(
        run_configs, epymarl_batteries, strict=True
    ):
        battery, demand, solar = agent_config["devices"]
        for field in ("capacity", "max_power", "end_soc_target"):
            assert battery[field] * 80.0 == pytest.approx(epymarl_battery[field])
        assert demand["peak_power_kW"] == 4.0
        assert solar["peak_power_kW"] == 3.0


def test_benchmark_constraint_coefficients_have_one_source_of_truth() -> None:
    hems_config = run_benchmark._sageflex_config(
        3,
        n_updates=1,
        conf_module=None,
        fleet="hems",
    )
    distnet_config = run_benchmark._sageflex_config(
        5,
        n_updates=1,
        conf_module="ippo_ieee13_d5",
        fleet="distnet",
    )
    scale_config = scale_distnet._sageflex_config(
        5,
        n_updates=1,
        n_envs=1,
        n_steps=1,
    )

    for name in ("soc_step", "soc_end", "substation"):
        assert hems_config.constraint_penalties[name] == BENCHMARK_CONSTRAINT_PENALTY
        assert hems_discrete_ep._CC[name] == BENCHMARK_CONSTRAINT_PENALTY
    for config in (distnet_config, scale_config):
        assert config.seed == run_benchmark.SEED
        assert config.hidden_dims == (run_benchmark.HIDDEN_DIM, run_benchmark.HIDDEN_DIM)
        for name in ("soc_step", "soc_end", "voltage"):
            assert config.constraint_penalties[name] == BENCHMARK_CONSTRAINT_PENALTY
            assert distnet_discrete_ep._CC[name] == BENCHMARK_CONSTRAINT_PENALTY


@pytest.mark.parametrize("n_agents", (3, 30, 1000))
def test_sageflex_hems_network_limits_match_scaled_epymarl(
    n_agents: int,
) -> None:
    environment_parameters = build_hems_environment_options(n_agents)["environment_parameters"]
    assert environment_parameters.capacity_scale == 1.0
    assert environment_parameters.substation_import_limit == pytest.approx(10.0 * n_agents / 3.0)
    assert environment_parameters.substation_export_limit == pytest.approx(
        8.0 * n_agents / 3.0
    )

    config = run_benchmark._sageflex_config(
        n_agents,
        n_updates=1,
        conf_module=None,
        fleet="hems",
    )
    assert config.environment_options["environment_parameters"] == environment_parameters
    assert config.seed == run_benchmark.SEED
    assert config.hidden_dims == (run_benchmark.HIDDEN_DIM, run_benchmark.HIDDEN_DIM)


@pytest.mark.parametrize("module", (compare, scale_distnet))
def test_benchmark_entry_points_reject_legacy_npz(
    module,
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(module, "RESULTS_DIR", tmp_path)
    tag = "cached"
    np.savez(
        tmp_path / f"{tag}.npz",
        n_updates=np.asarray([7]),
        n_agents=np.asarray([5]),
        n_envs=np.asarray([scale_distnet.N_ENVS]),
        n_steps=np.asarray([scale_distnet.N_STEPS]),
    )

    if module is compare:
        assert not module._matching_npz_exists(
            tag,
            framework="epymarl",
            n_agents=5,
            n_updates=7,
            epymarl_config="ippo_ns",
        )
    else:
        assert (
            module._matching_npz(
                tag,
                framework="EPyMARL",
                n_agents=5,
                n_updates=7,
                n_envs=module.N_ENVS,
                n_steps=module.N_STEPS,
                timeout_seconds=300.0,
            )
            is None
        )

    np.savez(
        tmp_path / f"{tag}.npz",
        n_updates=np.asarray([7]),
        n_agents=np.asarray([5]),
        n_envs=np.asarray([scale_distnet.N_ENVS]),
        n_steps=np.asarray([scale_distnet.N_STEPS]),
        data_pipeline=np.asarray([module.EPYMARL_DATA_PIPELINE]),
        status=np.asarray(["completed"]),
        return_mean=np.zeros(7, dtype=np.float32),
    )
    if module is compare:
        assert not module._matching_npz_exists(
            tag,
            framework="epymarl",
            n_agents=5,
            n_updates=7,
            epymarl_config="ippo_ns",
        )
    else:
        assert (
            module._matching_npz(
                tag,
                framework="EPyMARL",
                n_agents=5,
                n_updates=7,
                n_envs=module.N_ENVS,
                n_steps=module.N_STEPS,
                timeout_seconds=300.0,
            )
            is None
        )


@pytest.mark.parametrize("module", (compare, scale_distnet))
def test_benchmark_entry_points_reject_failed_current_pipeline_npz(
    module,
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(module, "RESULTS_DIR", tmp_path)
    tag = "failed"
    np.savez(
        tmp_path / f"{tag}.npz",
        n_updates=np.asarray([7]),
        n_agents=np.asarray([5]),
        n_envs=np.asarray([scale_distnet.N_ENVS]),
        n_steps=np.asarray([scale_distnet.N_STEPS]),
        data_pipeline=np.asarray([module.EPYMARL_DATA_PIPELINE]),
        status=np.asarray(["failed"]),
        return_mean=np.asarray([], dtype=np.float32),
    )
    if module is compare:
        assert not module._matching_npz_exists(
            tag,
            framework="epymarl",
            n_agents=5,
            n_updates=7,
            epymarl_config="ippo_ns",
        )
    else:
        assert (
            module._matching_npz(
                tag,
                framework="EPyMARL",
                n_agents=5,
                n_updates=7,
                n_envs=module.N_ENVS,
                n_steps=module.N_STEPS,
                timeout_seconds=300.0,
            )
            is None
        )


def test_scaling_cache_reuses_only_a_valid_partial_timeout(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(scale_distnet, "RESULTS_DIR", tmp_path)
    tag = "timeout"
    completed_env_steps = scale_distnet.ENV_STEPS_PER_UPDATE
    env_steps_per_second = completed_env_steps / 300.0
    np.savez(
        tmp_path / f"{tag}.npz",
        n_updates=np.asarray([7]),
        n_agents=np.asarray([5]),
        n_envs=np.asarray([scale_distnet.N_ENVS]),
        n_steps=np.asarray([scale_distnet.N_STEPS]),
        ppo_epochs=np.asarray([scale_distnet.PPO_EPOCHS]),
        env_steps_per_update=np.asarray(
            [scale_distnet.ENV_STEPS_PER_UPDATE]
        ),
        data_pipeline=np.asarray([scale_distnet.EPYMARL_DATA_PIPELINE]),
        data_protocol_sha256=np.asarray([data_protocol.configured_protocol_hash()]),
        fleet_contract=np.asarray([scale_distnet.SAGEFLEX_FLEET_CONTRACT]),
        return_contract=np.asarray(
            [scale_distnet.BENCHMARK_RETURN_CONTRACT]
        ),
        config_contract=np.asarray(
            [scale_distnet.BENCHMARK_CONFIG_CONTRACT]
        ),
        seed=np.asarray([scale_distnet.SEED]),
        hidden_dim=np.asarray([scale_distnet.HIDDEN_DIM]),
        epymarl_config=np.asarray([scale_distnet.EPYMARL_CONFIG]),
        epymarl_q_nstep=np.asarray([scale_distnet.EPYMARL_Q_NSTEP]),
        status=np.asarray(["timeout"]),
        completed_env_steps=np.asarray([completed_env_steps]),
        completed_updates=np.asarray([1]),
        target_env_steps=np.asarray(
            [7 * scale_distnet.ENV_STEPS_PER_UPDATE]
        ),
        capacity_scale=np.asarray([scale_distnet._capacity_scale(5)]),
        env_steps_per_sec_process=np.asarray([env_steps_per_second]),
        agent_steps_per_sec_process=np.asarray([env_steps_per_second * 5]),
        total_time=np.asarray([300.0]),
        timeout_seconds=np.asarray([300.0]),
        return_mean=np.zeros(1, dtype=np.float32),
        return_mean_steps=np.asarray(
            [scale_distnet.ENV_STEPS_PER_UPDATE],
            dtype=np.int64,
        ),
    )
    assert (
        scale_distnet._matching_npz(
            tag,
            framework="EPyMARL",
            n_agents=5,
            n_updates=7,
            n_envs=scale_distnet.N_ENVS,
            n_steps=scale_distnet.N_STEPS,
            timeout_seconds=300.0,
        )
        is not None
    )
    assert (
        scale_distnet._matching_npz(
            tag,
            framework="EPyMARL",
            n_agents=5,
            n_updates=7,
            n_envs=scale_distnet.N_ENVS,
            n_steps=scale_distnet.N_STEPS,
            timeout_seconds=600.0,
        )
        is None
    )

    invalid = scale_distnet._load_npz(tag)
    assert invalid is not None
    invalid["return_mean_steps"] = np.asarray([1], dtype=np.int64)
    np.savez(tmp_path / f"{tag}.npz", **invalid)
    assert (
        scale_distnet._matching_npz(
            tag,
            framework="EPyMARL",
            n_agents=5,
            n_updates=7,
            n_envs=scale_distnet.N_ENVS,
            n_steps=scale_distnet.N_STEPS,
            timeout_seconds=300.0,
        )
        is None
    )


def test_scaling_cache_reuses_sageflex_timeout_without_false_progress(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(scale_distnet, "RESULTS_DIR", tmp_path)
    tag = "jax-timeout"
    result = scale_distnet._sageflex_incomplete_result(
        status="timeout",
        elapsed=301.0,
        n_agents=5,
        n_updates=7,
        n_envs=scale_distnet.N_ENVS,
        n_steps=scale_distnet.N_STEPS,
        timeout_seconds=300.0,
    )
    result['data_protocol_sha256'] = np.asarray([data_protocol.configured_protocol_hash()])
    np.savez(tmp_path / f"{tag}.npz", **result)
    matcher_kwargs = {
        "framework": "SAGEflex",
        "n_agents": 5,
        "n_updates": 7,
        "n_envs": scale_distnet.N_ENVS,
        "n_steps": scale_distnet.N_STEPS,
        "timeout_seconds": 300.0,
    }
    assert scale_distnet._matching_npz(tag, **matcher_kwargs) is not None

    result["completed_env_steps"] = np.asarray(
        [scale_distnet.ENV_STEPS_PER_UPDATE]
    )
    result["completed_updates"] = np.asarray([1])
    result["env_steps_per_sec_process"] = np.asarray(
        [scale_distnet.ENV_STEPS_PER_UPDATE / 301.0]
    )
    result["agent_steps_per_sec_process"] = np.asarray(
        [5 * scale_distnet.ENV_STEPS_PER_UPDATE / 301.0]
    )
    np.savez(tmp_path / f"{tag}.npz", **result)
    assert scale_distnet._matching_npz(tag, **matcher_kwargs) is None


def test_fresh_epymarl_timeout_uses_only_the_strict_return_prefix(
    monkeypatch,
) -> None:
    class TimedOutProcess:
        pid = 123
        returncode = -15

        def __init__(self) -> None:
            self.calls = 0

        def communicate(self, timeout):
            self.calls += 1
            if self.calls == 1:
                raise scale_distnet.subprocess.TimeoutExpired("epymarl", timeout)
            return "", ""

    process = TimedOutProcess()
    monkeypatch.setattr(
        scale_distnet.subprocess,
        "Popen",
        lambda *args, **kwargs: process,
    )
    monkeypatch.setattr(
        scale_distnet.os,
        "killpg",
        lambda *args: None,
        raising=False,
    )
    monkeypatch.setattr(
        scale_distnet,
        "_find_latest_sacred_run",
        lambda *args, **kwargs: Path("fresh-run"),
    )
    monkeypatch.setattr(
        scale_distnet,
        "_parse_sacred_metrics",
        lambda _path: {
            "return_mean": np.asarray([1.0, 2.0]),
            "return_mean_steps": np.asarray(
                [
                    scale_distnet.ENV_STEPS_PER_UPDATE,
                    3 * scale_distnet.ENV_STEPS_PER_UPDATE,
                ]
            ),
        },
    )
    clock = iter((0.0, 300.0))
    monkeypatch.setattr(
        scale_distnet.time,
        "perf_counter",
        lambda: next(clock),
    )

    result = scale_distnet._run_epymarl_timeout(
        n_agents=5,
        n_updates=3,
        timeout_sec=300.0,
    )
    assert str(np.asarray(result["status"]).flat[0]) == "timeout"
    np.testing.assert_array_equal(result["return_mean"], np.asarray([1.0]))
    np.testing.assert_array_equal(
        result["return_mean_steps"],
        np.asarray([scale_distnet.ENV_STEPS_PER_UPDATE]),
    )
    assert int(np.asarray(result["completed_env_steps"]).flat[0]) == (
        scale_distnet.ENV_STEPS_PER_UPDATE
    )


def test_fresh_completed_epymarl_rejects_an_extra_return_point(
    monkeypatch,
) -> None:
    class CompletedProcess:
        returncode = 0

        @staticmethod
        def communicate(timeout):
            del timeout
            return "", ""

    monkeypatch.setattr(
        scale_distnet.subprocess,
        "Popen",
        lambda *args, **kwargs: CompletedProcess(),
    )
    monkeypatch.setattr(
        scale_distnet,
        "_find_latest_sacred_run",
        lambda *args, **kwargs: Path("fresh-run"),
    )
    env_steps = scale_distnet.ENV_STEPS_PER_UPDATE
    monkeypatch.setattr(
        scale_distnet,
        "_parse_sacred_metrics",
        lambda _path: {
            "return_mean": np.arange(4, dtype=np.float64),
            "return_mean_steps": (
                np.arange(1, 5, dtype=np.int64) * env_steps
            ),
        },
    )
    clock = iter((0.0, 1.0))
    monkeypatch.setattr(
        scale_distnet.time,
        "perf_counter",
        lambda: next(clock),
    )

    result = scale_distnet._run_epymarl_timeout(
        n_agents=5,
        n_updates=3,
        timeout_sec=300.0,
    )
    assert str(np.asarray(result["status"]).flat[0]) == "incomplete"


def test_scale_summary_excludes_incomplete_results_from_speedup() -> None:
    epymarl = {
        "status": np.asarray(["incomplete"]),
        "agent_steps_per_sec_process": np.asarray([100.0]),
    }
    sageflex = {
        "status": np.asarray(["completed"]),
        "agent_steps_per_sec_process": np.asarray([200.0]),
    }
    row = scale_distnet._row("test", 5, epymarl, sageflex)
    assert row["epymarl_agent_steps_per_sec_process"] == 0.0
    assert np.isnan(row["process_speedup"])


def test_scale_json_replaces_nonfinite_diagnostics_with_null(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(scale_distnet, "RESULTS_DIR", tmp_path)
    row = scale_distnet._row("agent_scaling", 5, None, None)
    scale_distnet._write_outputs([row], [], "portable")

    raw_json = (tmp_path / "portable.json").read_text(encoding="utf-8")
    assert "NaN" not in raw_json
    payload = json.loads(raw_json)
    assert payload[0]["process_speedup"] is None


@pytest.mark.parametrize("module", (run_benchmark, scale_distnet))
def test_epymarl_runner_never_reuses_a_previous_sacred_run(
    module,
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(module, "EPYMARL_DIR", tmp_path)
    runs_directory = (
        tmp_path
        / "results"
        / "sacred"
        / "ippo_ns"
        / "DistNetBattery-v0"
    )
    old_run = runs_directory / "1"
    old_run.mkdir(parents=True)
    previous_runs = set(
        module._sacred_run_dirs(
            module.EPYMARL_DIR,
            "DistNetBattery-v0",
            "ippo_ns",
        )
    )
    assert (
        module._find_latest_sacred_run(
            module.EPYMARL_DIR,
            "DistNetBattery-v0",
            "ippo_ns",
            previous_runs,
        )
        is None
    )

    new_run = runs_directory / "2"
    new_run.mkdir()
    assert (
        module._find_latest_sacred_run(
            module.EPYMARL_DIR,
            "DistNetBattery-v0",
            "ippo_ns",
            previous_runs,
        )
        == new_run
    )
