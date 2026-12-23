"""Scientific task agreement and complete-episode CS1 workload accounting."""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sageflex import build_experiment
from sageflex.algorithm_tools.rollout import slice_episode_step


STUDY = Path(__file__).resolve().parent
from demonstration_projects.case_study_1.scripts.worker_scaling import experiment_jobs, summarize_record
from demonstration_projects.case_study_1.scripts.worker_scaling import prepare_inputs
from demonstration_projects.case_study_1.scripts.worker_scaling import training_config
from demonstration_projects.case_study_1.scripts.worker_scaling import TransNetBatteryEnv
from demonstration_projects.case_study_1.scripts.worker_scaling import load_case
from sageflex.networks.transmission_nr_sparse import transmission_case_from_ppc


@pytest.fixture(autouse=True)
def isolated_profile_cache(tmp_path, monkeypatch):
    """Keep these standalone benchmark checks outside the researcher cache."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))


def test_gradmap_collects_transmission_adjoint_status(tmp_path):
    """A complete learner update carries the diagnostic through both network layers."""
    from sageflex.algorithms.gradmap import GRADMAP, TrainingConfig
    from demonstration_projects.case_study_1.scripts.worker_scaling import EnvironmentParameters, TransNetEnv

    prepare_inputs(tmp_path, 10, "case14")
    fleet = [dict(agent_name=f'battery_{i}', devices=[
        dict(type='battery', device_name='battery', capacity=capacity,
             max_power=power, end_soc_target=.5*capacity),
        dict(type='demand', device_name='demand', peak_power_kW=4.),
        dict(type='solar', device_name='solar', peak_power_kW=3.)])
        for i, (capacity, power) in enumerate(((8., 3.5), (9., 4.), (7.5, 3.2)))]
    config = TrainingConfig(algorithm=GRADMAP, environment=TransNetEnv, network_name='case14',
        data_path='distnet', action_type='continuous', seed=42,
        training_episode_order_seed=1241, evaluation_seed=12345,
        hours=24., dt=.25, num_parallel_envs=1, steps_per_environment_per_update=96,
        training_updates=1, agent_configs=fleet, hidden_dims=(32,32), activation='tanh',
        tracking_mode='disabled', selection_strategy='final', test_fraction=.1,
        validation_fraction=0., validation_seeds=(), evaluation_batch_size=1,
        profile_assignments={'assignment': {'agents':'shared', 'devices':{
            'demand':'sample_with_replacement','solar':'shared'}}, 'assignment_seed':42},
        constraint_penalties={'soc_step':50.,'soc_end':50.,
            'transmission_voltage':50.,'transmission_lineflow':50.},
        environment_options={'network_seed':42,'environment_parameters':EnvironmentParameters(
            case_path=str(tmp_path/'case.npz'),linear_solver='sparsax_klu',
            max_iterations=100,tolerance=1e-5)},proximal_updates=8,
        checkpoint_environment_step=False)
    with build_experiment(config, purpose="training", data_path=tmp_path) as runtime:
        episodes = runtime.episode_provider.contiguous(split="train", start=0, count=1)
        learner = runtime.learner
        state = learner.initialize(jax.random.PRNGKey(42))
        _, metrics = learner.update(state, episodes.profiles)
        observed = dict(zip(learner.metric_names, np.asarray(metrics.metric_values), strict=True))
        assert observed["environment_gradient_norm"] > 0
        assert observed["invalid_environment_gradient_fraction"] == 0
        assert observed["rejected_environment_gradient_fraction"] == 0


def test_full_episode_matches_independent_pandapower_task(tmp_path):
    """Protect bus placement, clipped battery dynamics, observations and rewards."""
    prepare_inputs(tmp_path, 4, "case14")
    job = dict(num_agents=3, num_envs=1, updates=1, capacity_scaler=10.0,
               transmission_case="case14", dataset_path=str(tmp_path),
               linear_solver="native_gmres", max_iterations=100,
               tolerance=1e-5, line_mva_limit=2500.0)
    config = training_config(job)
    progress_dir = tmp_path / "env_steps"
    progress_dir.mkdir()
    reference = TransNetBatteryEnv(tmp_path, n_agents=3, progress_dir=progress_dir)
    with build_experiment(config, purpose="training", data_path=tmp_path) as runtime:
        iterator = runtime.episode_provider.batches(
            split="train", batch_size=1, seed=42, shuffle=False, repeat=False,
        )
        batch = jax.tree.map(lambda leaf: leaf[0], next(iterator).profiles)
        iterator.close()
        env = runtime.environment
        state, time_step = env.reset(jax.random.PRNGKey(42), slice_episode_step(batch, 0))
        reference.reset(seed=42)
        reference.energy = np.asarray(state.stored_energy_kWh)[env.controllable_indices].copy()
        np.testing.assert_allclose(
            np.stack(tuple(time_step.observations.values())), reference.observations(),
            rtol=3e-5, atol=3e-5,
        )
        for step in range(96):
            actions = ((step // 8 + np.arange(3)) % 5).astype(np.int32)
            next_step = slice_episode_step(batch, min(step + 1, 95))
            state, time_step = env.step(jax.random.PRNGKey(step), state,
                                       {name: jnp.asarray([action]) for name, action in
                                        zip(env.agents, actions, strict=True)}, next_step)
            observations, rewards, terminal, _, _ = reference.step(actions)
            np.testing.assert_allclose(
                np.asarray(state.stored_energy_kWh)[env.controllable_indices],
                reference.energy, rtol=2e-5, atol=2e-6,
            )
            np.testing.assert_allclose(
                np.stack(tuple(time_step.observations.values())), observations,
                rtol=3e-5, atol=3e-5,
            )
            np.testing.assert_allclose(time_step.costs.raw_agent,
                                       reference.last_metrics["raw_cost_GBP"], rtol=2e-5, atol=2e-6)
            np.testing.assert_allclose(state.max_line_loading,
                                       reference.last_metrics["max_line_flow_MVA"],
                                       rtol=2e-5, atol=2e-4)
            constraints = time_step.constraints
            penalty = sum(constraints.normalised_agent_violations.values())
            penalty = penalty + sum(constraints.normalised_global_violations.values())
            constrained_rewards = np.asarray(list(time_step.rewards.values())) - np.asarray(penalty) * 0.05
            np.testing.assert_allclose(constrained_rewards, rewards, rtol=3e-5, atol=3e-6)
            assert bool(time_step.truncated) == terminal == (step == 95)
            assert not bool(time_step.terminated)
        assert sum(int(path.read_text()) for path in progress_dir.glob("*.steps")) == 96
        reference.reset()
        assert sum(int(path.read_text()) for path in progress_dir.glob("*.steps")) == 96


def test_scaling_records_count_complete_work_and_timeout_prefix(tmp_path):
    """B480 means 46,080 steps/update; timeouts never claim uncompleted work."""
    parameters = argparse.Namespace(
        agents=(10, 100, 300, 500, 1000), sageflex_agent_envs=480, epymarl_envs=10,
        n_updates=30, sageflex_updates=2, skip_epymarl=False, skip_sageflex=False,
        transmission_case="GBnetwork", capacity_scaler=10.0, line_mva_limit=2500.0,
        max_iterations=100, tolerance=1e-5, linear_solver="spineax_cudss", data_size=32,
    )
    jobs = experiment_jobs(parameters, tmp_path / "inputs", tmp_path)
    assert len(jobs) == 10
    job = next(job for job in jobs if job["framework"] == "sageflex" and job["num_envs"] == 480)
    assert job["episode_steps"] == 96
    assert job["transitions_per_update"] == 480 * 96
    completed = summarize_record(job, {"completed_updates": 2, "update_seconds": [2.0, 2.0]},
                                 10.0, 0, False)
    assert completed["completed_transitions"] == 2 * 480 * 96
    assert completed["steady_env_transitions_per_second"] == 480 * 96 / 2
    timeout = summarize_record(job, {"completed_updates": 1, "update_seconds": [2.0]},
                               600.0, -15, True)
    assert timeout["status"] == "timeout"
    assert timeout["completed_transitions"] == 480 * 96
    empty_timeout = summarize_record(job, {}, 600.0, -15, True)
    assert empty_timeout["process_env_transitions_per_second"] is None
    parameters.epymarl_envs = 100
    jobs = experiment_jobs(parameters, tmp_path / "inputs", tmp_path)
    assert all(job["num_envs"] == 100 and job["transitions_per_update"] == 9600
               for job in jobs if job["framework"] == "epymarl")
    assert all(point["num_envs"] == 100 for job in jobs if job["framework"] == "epymarl"
               for point in job["sweeps"] if point["name"] == "agent_scaling")


def test_gb_transformer_reference_preserves_common_admittance(tmp_path):
    """Nonzero transformer magnetization must retain the exported pi equations."""
    prepare_inputs(tmp_path, 4, "GBnetwork")
    reference = TransNetBatteryEnv(tmp_path, n_agents=10)
    reference.solve_power_flow(np.zeros(10, dtype=np.float32))
    common_case = transmission_case_from_ppc(load_case(tmp_path / "case.npz"))
    difference = reference._net._ppc["internal"]["Ybus"] - common_case.ybus
    assert np.max(np.abs(difference.data), initial=0.0) < 1e-9


def test_archive_timing_keeps_partial_environment_work_separate_from_updates():
    """Retain physical progress before PPO finishes; do not invent an update."""
    job = dict(framework="epymarl", updates=30, transitions_per_update=960, num_agents=1000)
    record = summarize_record(job, {"observed_env_transitions": 730}, 3600., -15, True)
    assert record["completed_updates"] == record["completed_transitions"] == 0
    assert record["steady_env_transitions_per_second"] is None
    assert record["observed_env_transitions"] == 730
    assert record["archive_training_seconds"] == record["archive_total_seconds"] == 3600.
    assert record["archive_env_transitions_per_second"] == 730 / 3600
    assert record["archive_agent_transitions_per_second"] == 730000 / 3600
    failed = summarize_record(job, {"observed_env_transitions": 730}, 300., 1, False)
    assert failed["observed_env_transitions"] == 730
    assert failed["archive_env_transitions_per_second"] is None
    assert failed["archive_total_env_transitions_per_second"] is None
    job = dict(framework="sageflex", updates=2, transitions_per_update=960, num_agents=1000)
    record = summarize_record(job, {"completed_updates": 2, "update_seconds": [1., 1.],
                                  "train_only_seconds": 2.5, "compile_first_update_seconds": 4.},
                              12., 0, False)
    assert record["archive_training_seconds"] == 2.5
    assert record["archive_total_seconds"] == 6.5
    assert record["archive_env_transitions_per_second"] == 1920 / 2.5
    assert record["archive_total_env_transitions_per_second"] == 1920 / 6.5


@pytest.mark.parametrize("network,num_agents", [("case14", 10), ("case118", 10), ("GBnetwork", 1000)])
def test_prepared_newton_matches_public_full_episode(network, num_agents, tmp_path):
    """Protect retained pi admittance, bus maps, branch flows and changing loads."""
    prepare_inputs(tmp_path, 4, network)
    public = TransNetBatteryEnv(tmp_path, n_agents=num_agents)
    prepared = TransNetBatteryEnv(tmp_path, n_agents=num_agents, prepared_power_flow=True)
    public.reset(seed=42)
    prepared.reset(seed=42)
    for step in range(96):
        actions = ((step // 8 + np.arange(num_agents)) % 5).astype(np.int32)
        public_observation, public_reward, public_terminal, _, _ = public.step(actions)
        observation, reward, terminal, _, _ = prepared.step(actions)
        np.testing.assert_allclose(observation, public_observation, rtol=3e-5, atol=3e-6)
        np.testing.assert_allclose(reward, public_reward, rtol=3e-5, atol=3e-6)
        for name in public.last_metrics:
            np.testing.assert_allclose(prepared.last_metrics[name], public.last_metrics[name],
                                       rtol=3e-5, atol=3e-6)
        assert terminal == public_terminal == (step == 95)
