"""Protect complete IPPO semantics and the declared GPU interaction boundaries."""

from pathlib import Path
import argparse
from functools import partial

import jax
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
from demonstration_projects.case_study_1.scripts.compilation import compile_boundary, diagnose_update
from demonstration_projects.case_study_1.scripts.compilation import preload_training, training_config
from sageflex import build_experiment
from sageflex.algorithms.ippo import IPPOLearner


@pytest.mark.parametrize("environment,network,num_agents", [("HEMS", "hems", 10), ("DistNetEnv", "ieee123", 100)])
def test_six_boundaries_match_current_complete_learner_state(environment, network, num_agents, tmp_path, monkeypatch):
    """Catch changed RNG, profiles, episode ends, advantages, Adam or loop carry."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    dataset = (
        ROOT / "demonstration_projects/case_study_1/data/distnet"
        if environment == "DistNetEnv" else ROOT / "data/hems"
    )
    job = dict(environment=environment, network=network, num_agents=num_agents, num_envs=2,
               seed=42, episode_steps=96, trainer_updates=2, repetitions=1,
               hidden_dims=[16,16], ppo_epochs=2, dataset_path=str(dataset))
    with build_experiment(training_config(job), purpose="training", data_path=dataset) as runtime:
        concrete_learner = IPPOLearner(runtime.config, runtime.environment)
        initial = runtime.learner.initialize(jax.random.PRNGKey(42))
        batches, stacked_profiles, episode_ids = preload_training(runtime, job)
        assert len(episode_ids) == 2
        training_ids = set(runtime.episode_provider.get_split_episode_ids("train"))
        assert all(episode_id in training_ids for batch_ids in episode_ids for episode_id in batch_ids)
        reference = initial
        reference_metrics = []
        for profiles in batches:
            reference, metrics = runtime.learner.update(reference, profiles)
            reference_metrics.append(metrics)
        reference_metrics = jax.tree.map(lambda *updates: np.stack(updates), *reference_metrics)
        jax.block_until_ready(reference)
        diagnostic_state, (diagnostic_metrics, checks) = jax.jit(partial(jax.lax.scan, partial(diagnose_update, concrete_learner)))(initial, stacked_profiles)
        assert np.all(np.asarray(checks["active_steps"]) == 96)
        assert np.all(np.asarray(checks["converged_steps"]) == 96)
        assert np.all(np.asarray(checks["failed_active_steps"]) == 0)
        for actual, expected in zip(jax.tree.leaves(diagnostic_state), jax.tree.leaves(reference), strict=True):
            np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=3e-6)
        for boundary in ("host_bridge", "split_device", "step", "rollout", "update", "trainer"):
            program, compile_times = compile_boundary(concrete_learner, boundary, initial, batches[0], 2)
            state, metrics = program(initial, batches, stacked_profiles)
            jax.block_until_ready((state, metrics))
            assert compile_times and all(duration > 0 for duration in compile_times.values())
            for actual, expected in zip(jax.tree.leaves((state, metrics)),
                                        jax.tree.leaves((reference, reference_metrics)), strict=True):
                assert np.isfinite(np.asarray(actual)).all()
                assert np.isfinite(np.asarray(expected)).all()
                if np.issubdtype(np.asarray(actual).dtype, np.integer):
                    np.testing.assert_array_equal(actual, expected)
                else:
                    np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=3e-6)
            assert int(state.update_count) == 2
            if jax.default_backend() == "gpu":
                for guard, direction in (
                    (jax.transfer_guard_device_to_host, "device-to-host"),
                    (jax.transfer_guard_host_to_device, "host-to-device"),
                ):
                    with guard("disallow_explicit"):
                        if boundary == "host_bridge":
                            with pytest.raises(jax.errors.JaxRuntimeError, match=f"Disallowed {direction} transfer"):
                                program(initial, batches, stacked_profiles)
                        else:
                            resident_state, resident_metrics = program(initial, batches, stacked_profiles)
                            jax.block_until_ready((resident_state, resident_metrics))


def test_boundary_records_count_complete_trainers_and_null_incomplete_work(tmp_path):
    """Keep repeated trainer work and environment transitions distinct from agents."""
    from demonstration_projects.case_study_1.scripts.compilation import jit_jobs, jit_record
    parameters = argparse.Namespace(
        jit_envs=("HEMS", "DistNetEnv"), jit_network="ieee123", jit_distnet_agents=100,
        jit_batches=(10,60,120,240,480), jit_seeds=(42,43,44), jit_agents=10,
        jit_updates=10, jit_repetitions=3, jit_hidden_dims=(16,16), jit_ppo_epochs=10,
    )
    jobs = jit_jobs(parameters, tmp_path)
    assert len(jobs) == 180
    assert {job["boundary"] for job in jobs} == {"host_bridge", "split_device", "step", "rollout", "update", "trainer"}
    job = next(job for job in jobs if job["num_envs"] == 480 and job["boundary"] == "trainer")
    record = jit_record(job, {"completed_updates": 30, "trainer_seconds": [2.,2.,2.],
                                   "complete_episode_verification": {"status": "passed"}}, 12., 0, False)
    assert record["completed_transitions"] == 30 * 480 * 96
    assert record["mean_update_seconds"] == 0.2
    assert record["env_transitions_per_second"] == 480 * 96 / 0.2
    incomplete = jit_record(job, {}, 900., -15, True)
    assert incomplete["status"] == "timeout"
    assert incomplete["mean_update_seconds"] is None
    assert incomplete["env_transitions_per_second"] is None
