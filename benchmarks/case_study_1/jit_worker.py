"""One isolated continuous-IPPO JIT-boundary measurement on saved inputs."""

from functools import partial
import hashlib
import json
from pathlib import Path
import sys
import time

from flax import serialization
import jax
import jax.numpy as jnp
import numpy as np

from sageflex import build_experiment
from sageflex.algorithms.ippo import IPPO, IPPOLearner, TrainingConfig
from sageflex.envs import HEMS, DistNetEnv
from sageflex.envs.distnet_env import EnvironmentParameters

from benchmarks.case_study_1.jit_boundaries import (
    compile_boundary, diagnose_training, evaluate_and_sample_policy, prepare_rollout,
)


class BenchmarkHEMS(HEMS):
    """Keep failed network status visible in the benchmark cost diagnostic."""

    def costs(self, previous_state, actions, device_output, agent_metrics,
              power_flow_output, next_state):
        costs = super().costs(previous_state, actions, device_output, agent_metrics,
                              power_flow_output, next_state)
        return costs.replace(raw_global_extra=jnp.where(
            power_flow_output.status.converged, costs.raw_global_extra, jnp.nan,
        ))


class BenchmarkDistNetEnv(DistNetEnv):
    """Expose failed power flow as invalid benchmark cost in every boundary."""

    def costs(self, previous_state, actions, device_output, agent_metrics,
              power_flow_output, next_state):
        costs = super().costs(previous_state, actions, device_output, agent_metrics,
                              power_flow_output, next_state)
        return costs.replace(raw_global_extra=jnp.where(
            power_flow_output.status.converged, costs.raw_global_extra, jnp.nan,
        ))


def training_config(job):
    """Build the fixed per-environment fleet and policy for every boundary."""
    capacities = (8.0, 9.0, 7.5, 8.5, 10.0)
    powers = (3.5, 4.0, 3.2, 3.7, 4.4)
    agents = [dict(agent_name=f"battery_{index}", devices=[
        dict(type="battery", device_name="battery", capacity=capacities[index % 5],
             max_power=powers[index % 5], end_soc_target=0.5 * capacities[index % 5]),
        dict(type="demand", device_name="demand", peak_power_kW=4.0),
        dict(type="solar", device_name="solar", peak_power_kW=3.0),
    ]) for index in range(job["num_agents"])]
    is_distribution = job["environment"] == "DistNetEnv"
    options = {"network_seed": 42}
    if is_distribution:
        options["environment_parameters"] = EnvironmentParameters(
            feeder_base_load_scale=0.2, distribution_power_flow="explicit_zbus",
            distribution_linear_solver="native_bicgstab", distribution_derivative="implicit",
        )
    return TrainingConfig(
        algorithm=IPPO, environment=BenchmarkDistNetEnv if is_distribution else BenchmarkHEMS,
        network_name=job["network"] if is_distribution else "hems",
        data_path="cs1-jit", action_type="continuous", seed=job["seed"],
        hours=24, dt=0.25, agent_configs=agents,
        num_parallel_envs=job["num_envs"], steps_per_environment_per_update=job["episode_steps"],
        training_updates=job["trainer_updates"],
        hidden_dims=tuple(job["hidden_dims"]), activation="tanh", initial_log_std=0.0,
        learning_rate=3e-4, ppo_epochs=job["ppo_epochs"], num_minibatches=1,
        gamma=0.9999, gae_lambda=0.95, clip_epsilon=0.2,
        entropy_coefficient=0.002, value_loss_coefficient=0.25, max_gradient_norm=0.5,
        anneal_learning_rate=False, tracking_mode="disabled", selection_strategy="final",
        validation_fraction=0.0, validation_seeds=(), test_fraction=0.25,
        profile_assignments={"assignment": {"agents": "shared", "devices": {
            "demand": "shared", "solar": "shared"},
            "network": {"distribution_demand": "shared"} if is_distribution else {}},
            "assignment_seed": 42},
        constraint_penalties={"soc_step": 50.0, "soc_end": 50.0,
                              "voltage" if is_distribution else "substation": 50.0},
        environment_options=options,
    )


def preload_training(runtime, job):
    """Load one complete training sequence, reused by each timing repetition."""
    iterator = runtime.episode_provider.batches(
        split="train", batch_size=job["num_envs"], seed=job["seed"] + 1000,
        shuffle=True, repeat=True,
    )
    batches, episode_ids = [], []
    try:
        for _ in range(job["trainer_updates"]):
            batch = next(iterator)
            batches.append(jax.device_put(batch.profiles))
            episode_ids.append([episode.source_block_id for episode in batch.metadata])
        stacked = jax.tree.map(lambda *updates: jnp.stack(updates), *batches)
        jax.block_until_ready((batches, stacked))
    finally:
        iterator.close()
    return tuple(batches), stacked, episode_ids


def tree_digest(tree):
    digest = hashlib.sha256()
    for leaf in jax.tree.leaves(tree):
        array = np.asarray(leaf)
        digest.update(str(array.shape).encode())
        digest.update(str(array.dtype).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def write_progress(path, document):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def compare_learner_states(actual_state, reference_state):
    """Report long-training float differences; RNG/counters must remain exact."""
    comparison = {}
    for name, actual_tree, reference_tree in (
        ("params", actual_state.params, reference_state.params),
        ("opt_state", actual_state.opt_state, reference_state.opt_state),
        ("constraint_multipliers", actual_state.constraint_multipliers, reference_state.constraint_multipliers),
        ("rng", actual_state.rng, reference_state.rng),
        ("update_count", actual_state.update_count, reference_state.update_count),
    ):
        leaves = []
        for (path, actual), reference in zip(jax.tree_util.tree_flatten_with_path(actual_tree)[0],
                                            jax.tree.leaves(reference_tree), strict=True):
            actual, reference = np.asarray(actual), np.asarray(reference)
            assert np.isfinite(actual).all() and np.isfinite(reference).all()
            if actual.dtype.kind in "biu":
                np.testing.assert_array_equal(actual, reference)
            absolute = np.abs(actual.astype(np.float64) - reference.astype(np.float64))
            leaves.append({"path": str(path), "max_absolute_difference": float(absolute.max(initial=0)),
                           "within_short_regression_tolerance": bool(np.allclose(actual, reference, rtol=3e-5, atol=3e-6))})
        comparison[name] = {"max_absolute_difference": max((leaf["max_absolute_difference"] for leaf in leaves), default=0),
                            "within_short_regression_tolerance": all(leaf["within_short_regression_tolerance"] for leaf in leaves),
                            "leaves": leaves}
    return comparison


def verify_complete_training(job, learner, public_learner, initial, batches, profiles,
                             final_state, final_metrics, profile_digest):
    """Certify complete physical work and report comparisons with public IPPO."""
    scientific_job = {name: content for name, content in job.items()
                      if name not in {"id", "boundary", "boundary_definition",
                                      "interaction_host_materialization", "repetitions", "verification_dir"}}
    identity = {"scientific_job": scientific_job, "initial_state_sha256": tree_digest(initial),
                "profiles_sha256": profile_digest}
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    directory = Path(job["verification_dir"])
    directory.mkdir(exist_ok=True)
    record_path = directory / f"{digest}.json"
    state_path = directory / f"{digest}.state.msgpack"
    if record_path.exists():
        verification = json.loads(record_path.read_text())
        reference = serialization.from_bytes(final_state, state_path.read_bytes())
    else:
        reference, reference_metrics = initial, []
        for batch in batches:
            reference, metrics = public_learner.update(reference, batch)
            reference_metrics.append(metrics.metric_values)
        jax.block_until_ready((reference, reference_metrics))
        reference_metrics = np.stack(reference_metrics)
        assert np.isfinite(reference_metrics).all()
        diagnostic_state, (diagnostic_metrics, checks) = jax.jit(partial(diagnose_training, learner))(initial, profiles)
        jax.block_until_ready((diagnostic_state, diagnostic_metrics, checks))
        assert np.isfinite(np.asarray(diagnostic_metrics.metric_values)).all()
        assert np.all(np.asarray(checks["active_steps"]) == job["episode_steps"])
        assert np.all(np.asarray(checks["converged_steps"]) == job["episode_steps"])
        assert np.all(np.asarray(checks["failed_active_steps"]) == 0)
        verification = {"identity": identity, "sha256": digest, "status": "passed",
                        "status_scope": "Complete physical work counts from an independent diagnostic replay; finite-cost markers certify successful active steps in timed runs. Long floatstate equality is not asserted.",
                        "counts_by_update_and_environment": jax.tree.map(lambda array: np.asarray(array).tolist(), checks),
                        "reference_metrics": reference_metrics.tolist(),
                        "reference": "Ordinary public IPPO update calls, not the solver-diagnostic program.",
                        "diagnostic_state_difference": compare_learner_states(diagnostic_state, reference),
                        "state_sha256": tree_digest(reference), "state_path": str(state_path)}
        state_path.write_bytes(serialization.to_bytes(jax.device_get(reference)))
        record_path.write_text(json.dumps(verification, indent=2) + "\n")
    metric_difference = np.asarray(final_metrics) - np.asarray(verification["reference_metrics"])
    return {"record": str(record_path), "identity_sha256": digest, "status": "passed",
            "status_scope": "Complete96-step converged physical work, finite states and exact RNG/counters; long-training float equality is reported separately.",
            "state_difference_from_public": compare_learner_states(final_state, reference),
            "max_metric_difference_from_public": float(np.abs(metric_difference).max(initial=0)),
            "metrics_within_short_regression_tolerance": bool(np.allclose(final_metrics, verification["reference_metrics"], rtol=3e-5, atol=3e-6))}


def run(job, progress_path):
    progress = {"completed_updates": 0, "trainer_seconds": [], "metrics": [],
                "backend": jax.default_backend(), "devices": [str(device) for device in jax.devices()]}
    started = time.perf_counter()
    with build_experiment(training_config(job), purpose="training", data_path=job["dataset_path"]) as runtime:
        learner = IPPOLearner(runtime.config, runtime.environment)
        initial = learner.initialize(jax.random.PRNGKey(job["seed"]))
        progress["initial_state_sha256"] = tree_digest(initial)
        initial_path = progress_path.with_suffix(".initial.msgpack")
        initial_path.write_bytes(serialization.to_bytes(jax.device_get(initial)))
        progress["initial_state_path"] = str(initial_path)
        if job["environment"] == "DistNetEnv":
            physical_model = runtime.environment.network.feeder.pf_model
            progress["solver_settings"] = {
                "iteration_budget": int(physical_model.N_iter),
                "voltage_tolerance_V": float(physical_model.tol_v),
                "current_tolerance_A": float(physical_model.tol_i),
                "impedance_dtype": str(physical_model.Z_jax.dtype),
            }
        batches, stacked_profiles, episode_ids = preload_training(runtime, job)
        progress.update(setup_preload_seconds=time.perf_counter() - started,
                        profile_sha256=tree_digest(stacked_profiles),
                        episode_ids=episode_ids, metric_names=list(learner.metric_names))
        interface_started = time.perf_counter()
        _, _, rollout_shape, _ = jax.eval_shape(partial(prepare_rollout, learner), initial, batches[0])
        policy_shape = jax.eval_shape(partial(evaluate_and_sample_policy, learner), initial.params, rollout_shape)

        def payload_spec(array):
            return {"shape": list(array.shape), "dtype": str(array.dtype),
                    "bytes": int(np.prod(array.shape)) * np.dtype(array.dtype).itemsize}

        actions = payload_spec(policy_shape.environment_actions)
        observations = {group: payload_spec(array) for group, array in policy_shape.observations.items()}
        bridge_bytes = actions["bytes"] + sum(spec["bytes"] for spec in observations.values())
        has_host_bridge = job["boundary"] == "host_bridge"
        progress["interaction_interface"] = {
            "actions": actions, "observations": observations,
            "logical_host_round_trips_per_step": 2 if has_host_bridge else 0,
            "payload_bytes_per_direction_per_step": bridge_bytes if has_host_bridge else 0,
            "payload_bytes_per_direction_per_update": bridge_bytes * job["episode_steps"] if has_host_bridge else 0,
            "byte_scope": "Derived array payload sizes, not measured PCIe bus traffic; protocol overhead and internal device buffers are excluded.",
            "resident_state": "Policy parameters, environment state, learner state and preloaded profiles stay on the selected GPU.",
        }
        progress["interface_shape_seconds"] = time.perf_counter() - interface_started
        prepare_started = time.perf_counter()
        program, durations = compile_boundary(learner, job["boundary"], initial,
                                               batches[0], job["trainer_updates"])
        progress.update(compile_stages_seconds=durations, compile_seconds=sum(durations.values()),
                        program_preparation_seconds=time.perf_counter() - prepare_started)
        started = time.perf_counter()
        warmed_state, warmed_metrics = program(initial, batches, stacked_profiles)
        jax.block_until_ready((warmed_state, warmed_metrics))
        progress["warmup_seconds"] = time.perf_counter() - started
        if not np.isfinite(np.asarray(warmed_metrics.metric_values)).all():
            raise FloatingPointError("Non-finite discarded warm-up metrics.")
        del warmed_state, warmed_metrics
        write_progress(progress_path, progress)
        repeated_states = []
        for repetition in range(job["repetitions"]):
            started = time.perf_counter()
            state, metrics = program(initial, batches, stacked_profiles)
            jax.block_until_ready((state, metrics))
            elapsed = time.perf_counter() - started
            metric_values = np.asarray(metrics.metric_values)
            if not np.isfinite(metric_values).all():
                raise FloatingPointError("Non-finite learner metrics invalidate this timing point.")
            host_state = jax.device_get(state)
            if not all(np.isfinite(np.asarray(leaf)).all() for leaf in jax.tree.leaves(host_state)):
                raise FloatingPointError("Non-finite final learner state invalidates this timing point.")
            repeated_states.append(host_state)
            repetition_path = progress_path.with_suffix(f".repeat{repetition}.msgpack")
            repetition_path.write_bytes(serialization.to_bytes(host_state))
            progress.setdefault("repetition_state_paths", []).append(str(repetition_path))
            progress["trainer_seconds"].append(elapsed)
            progress["metrics"].append(metric_values.tolist())
            progress["completed_updates"] += job["trainer_updates"]
            write_progress(progress_path, progress)
            print(f"{job['id']} trainer repetition {repetition + 1}: {elapsed:.6f}s", flush=True)
        progress["final_state_sha256"] = tree_digest(state)
        if not all(np.isfinite(np.asarray(leaf)).all() for leaf in jax.tree.leaves(state)):
            raise FloatingPointError("Non-finite final learner state invalidates this timing point.")
        started = time.perf_counter()
        progress["complete_episode_verification"] = verify_complete_training(
            job, learner, runtime.learner, initial, batches, stacked_profiles, state,
            progress["metrics"][-1], progress["profile_sha256"],
        )
        progress["verification_seconds"] = time.perf_counter() - started
        progress["identical_program_replay_differences"] = [
            compare_learner_states(repeated, repeated_states[0]) for repeated in repeated_states[1:]
        ]
        state_path = progress_path.with_suffix(".state.msgpack")
        state_path.write_bytes(serialization.to_bytes(jax.device_get(state)))
        progress.update(status="completed", jax_x64=bool(jax.config.jax_enable_x64),
                        final_state_path=str(state_path))
        write_progress(progress_path, progress)


if __name__ == "__main__":
    job_path = Path(sys.argv[1])
    run(json.loads(job_path.read_text()), job_path.with_suffix(".progress.json"))
