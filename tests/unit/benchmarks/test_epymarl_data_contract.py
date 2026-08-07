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
from bench_envs import distnet_discrete_ep
from bench_envs import hems_discrete_ep
from bench_envs.hems_discrete_ep import (
    DATA_SPLIT_SEED,
    DEMAND_PEAK_POWER_KW,
    EPISODE_LENGTH,
    HEMSBatteryEnv,
    NUM_SHARED_EPISODES,
    NUM_TRAIN_EPISODES,
    SHARED_PROFILE_ID,
    SOLAR_PEAK_POWER_KW,
    _load_all_profiles,
)
from bench_envs.scaled_bat_ep import ScaledBatteryEnv
from fleet_configs import BENCHMARK_CONSTRAINT_COEFF, build_hems_env_kwargs
from sageflex import load_config
from sageflex_runner import run_sageflex_learner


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
    np.random.default_rng(DATA_SPLIT_SEED).shuffle(expected_ids)
    np.testing.assert_array_equal(
        train_env._source_episode_ids, expected_ids[:NUM_TRAIN_EPISODES]
    )
    np.testing.assert_array_equal(
        test_env._source_episode_ids, expected_ids[NUM_TRAIN_EPISODES:]
    )
    assert train_env._n_episodes == 6
    assert test_env._n_episodes == 2
    assert set(train_env._source_episode_ids).isdisjoint(test_env._source_episode_ids)
    assert set(train_env._source_episode_ids) | set(
        test_env._source_episode_ids
    ) == set(range(NUM_SHARED_EPISODES))


def test_scaled_epymarl_env_keeps_passive_peaks_independent_of_batteries(
    canonical_data_dir: Path,
) -> None:
    env = ScaledBatteryEnv(
        n_agents=30,
        data_dir=str(canonical_data_dir),
        mode="train",
    )
    assert env.demand.shape == (6, 30, 96)
    assert env.solar.shape == (6, 30, 96)
    assert float(env.demand.max()) == pytest.approx(4.0)
    assert float(env.solar.max()) == pytest.approx(3.0)


def test_distnet_epymarl_env_uses_the_same_passive_profile_contract(
    canonical_data_dir: Path,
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
        data_dir=str(canonical_data_dir),
        n_agents=5,
        mode="test",
        capacity_scaler=1.0,
    )
    assert env.demand.shape == (2, 5, 96)
    assert env.solar.shape == (2, 5, 96)
    assert float(env.demand.max()) <= 4.0
    assert float(env.solar.max()) <= 3.0


def test_epymarl_env_rejects_unknown_data_mode(canonical_data_dir: Path) -> None:
    with pytest.raises(ValueError, match="mode must be exactly"):
        HEMSBatteryEnv(data_dir=str(canonical_data_dir), mode="validation")


def _epymarl_result() -> dict[str, np.ndarray]:
    env_steps_per_update = run_benchmark.N_ENVS * run_benchmark.N_STEPS
    return {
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
        "cost",
        "actor_loss",
        "critic_loss",
        "entropy",
        "ratio",
        "vio_soc_step",
        "vio_soc_end",
        "vio_voltage",
        "vio_network_failure",
    )
    result = {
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


def test_jax_return_counts_local_and_global_constraint_ownership() -> None:
    result = _sageflex_plot_result()
    result["cost"] = np.zeros(7, dtype=np.float32)
    result["vio_soc_step"] = np.ones(7, dtype=np.float32)
    result["vio_soc_end"] = np.full(7, 2.0, dtype=np.float32)
    result["vio_voltage"] = np.full(7, 3.0, dtype=np.float32)

    expected_penalty = plot_ieee13_n5.BENCHMARK_CONSTRAINT_COEFF * (
        1.0 + 2.0 + plot_ieee13_n5.N_AGENTS * 3.0
    )
    np.testing.assert_allclose(
        plot_ieee13_n5._jax_return(result),
        -expected_penalty / 1000.0,
    )

    result["vio_network_failure"] = np.ones(7, dtype=np.float32)
    with pytest.raises(ValueError, match="requires zero network failures"):
        plot_ieee13_n5._jax_return(result)
    with pytest.raises(ValueError, match="requires zero network failures"):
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
            if name != "vio_voltage"
        ]
    )
    del missing_return_metric["vio_voltage"]
    np.savez(tmp_path / "jax.npz", **missing_return_metric)
    assert not compare._matching_npz_exists(
        "jax",
        framework="sageflex",
        n_agents=5,
        n_updates=7,
    )

    failed_network = _sageflex_plot_result()
    failed_network["vio_network_failure"] = np.ones(7, dtype=np.float32)
    np.savez(tmp_path / "jax.npz", **failed_network)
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


def test_sageflex_benchmark_runner_uses_the_current_learner_api() -> None:
    config_path = (
        Path(__file__).resolve().parents[3]
        / "conf"
        / "ippo_hems_smoke_2node.py"
    )
    config = load_config(str(config_path))

    history, jit_seconds, train_seconds, num_agents = run_sageflex_learner(
        config
    )

    assert num_agents == 1
    assert jit_seconds > 0.0
    assert train_seconds > 0.0
    assert tuple(history) == (
        "episode_return_mean",
        "cost",
        "normalized_constraint_violation_mean",
        "actor_loss",
        "critic_loss",
        "entropy",
        "ratio",
        "approx_kl",
        "clip_fraction",
        "vio_soc_step",
        "vio_soc_end",
        "vio_temp_step",
        "vio_temp_end",
        "vio_gen_ramp",
        "vio_substation",
        "vio_network_failure",
    )
    assert all(values.shape == (1,) for values in history.values())
    assert all(values.dtype == np.float32 for values in history.values())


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
            "capacity_scaler": np.asarray(
                [scale_distnet._capacity_scaler(5)]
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
    run_epymarl._merge_env_kwargs("HEMS_BATTERY_KWARGS_JSON")
    kwargs = json.loads(os.environ["HEMS_BATTERY_KWARGS_JSON"])
    assert kwargs == {"n_agents": 3, "data_dir": run_epymarl.DATA_DIR}


@pytest.mark.parametrize("n_agents", (5, 9))
def test_distnet_sageflex_fleet_matches_epymarl_battery_parameters(
    n_agents: int,
) -> None:
    run_configs = run_benchmark._build_agent_configs(n_agents, "distnet")
    scale_configs = scale_distnet.build_distnet_agent_configs(n_agents)
    assert run_configs == scale_configs

    epymarl_batteries = distnet_discrete_ep._scale_batteries(
        distnet_discrete_ep._tile_batteries(n_agents),
        distnet_discrete_ep._default_capacity_scaler(n_agents),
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
        assert hems_config.constraint_coeffs[name] == BENCHMARK_CONSTRAINT_COEFF
        assert hems_discrete_ep._CC[name] == BENCHMARK_CONSTRAINT_COEFF
    for config in (distnet_config, scale_config):
        assert config.seed == run_benchmark.SEED
        assert config.hidden_dim == run_benchmark.HIDDEN_DIM
        for name in ("soc_step", "soc_end", "voltage"):
            assert config.constraint_coeffs[name] == BENCHMARK_CONSTRAINT_COEFF
            assert distnet_discrete_ep._CC[name] == BENCHMARK_CONSTRAINT_COEFF


@pytest.mark.parametrize("n_agents", (3, 30, 1000))
def test_sageflex_hems_network_limits_match_scaled_epymarl(
    n_agents: int,
) -> None:
    env_params = build_hems_env_kwargs(n_agents)["env_params"]
    assert env_params.capacity_scaler == 1.0
    assert env_params.substation_cap == pytest.approx(10.0 * n_agents / 3.0)
    assert env_params.substation_cap_reverse == pytest.approx(
        8.0 * n_agents / 3.0
    )

    config = run_benchmark._sageflex_config(
        n_agents,
        n_updates=1,
        conf_module=None,
        fleet="hems",
    )
    assert config.env_kwargs["env_params"] == env_params
    assert config.seed == run_benchmark.SEED
    assert config.hidden_dim == run_benchmark.HIDDEN_DIM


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
        capacity_scaler=np.asarray([scale_distnet._capacity_scaler(5)]),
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
    monkeypatch.setattr(scale_distnet.os, "killpg", lambda *args: None)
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
    run_root = (
        tmp_path
        / "results"
        / "sacred"
        / "ippo_ns"
        / "DistNetBattery-v0"
    )
    old_run = run_root / "1"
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

    new_run = run_root / "2"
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
