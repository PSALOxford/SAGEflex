"""Run one current SAGEflex IPPO case in an isolated benchmark process."""

import json
from pathlib import Path
import sys
import time

import jax
import numpy as np

from sageflex import build_experiment
from sageflex.algorithms.ippo import IPPO, TrainingConfig

from benchmarks.case_study_1.transnet_common import EPISODE_STEPS, HIDDEN_DIMS, PPO_EPOCHS, SEED, battery_parameters
from benchmarks.case_study_1.transnet_env import EnvironmentParameters, TransNetEnv


def training_config(job):
    agents = []
    for index, (capacity, power, target, solar_scale) in enumerate(
        battery_parameters(job["num_agents"], job["capacity_scaler"])
    ):
        agents.append({"agent_name": f"bat_{index}", "devices": [
            {"type": "battery", "device_name": "storage", "capacity": float(capacity),
             "max_power": float(power), "end_soc_target": float(target)},
            {"type": "demand", "device_name": "demand", "peak_power_kW": 1.0},
            {"type": "solar", "device_name": "solar", "peak_power_kW": float(power * solar_scale)},
        ]})
    return TrainingConfig(
        algorithm=IPPO, environment=TransNetEnv, network_name=job["transmission_case"],
        data_path="cs1-transnet", agent_configs=agents,
        action_type="discrete", discrete_action_bins=5, seed=SEED,
        num_parallel_envs=job["num_envs"], steps_per_environment_per_update=EPISODE_STEPS,
        training_updates=job["updates"], ppo_epochs=PPO_EPOCHS, num_minibatches=1,
        hidden_dims=HIDDEN_DIMS, learning_rate=3e-4, gamma=0.9999, gae_lambda=0.95,
        clip_epsilon=0.2, entropy_coefficient=0.002, value_loss_coefficient=0.25,
        max_gradient_norm=0.5, activation="relu", anneal_learning_rate=False,
        tracking_mode="disabled", test_fraction=0.25, validation_fraction=0.0,
        constraint_penalties={"soc_step": 50.0, "soc_end": 50.0,
                              "transmission_voltage": 50.0, "transmission_lineflow": 50.0},
        profile_assignments={"assignment": {"agents": "shared", "devices": {
            "demand": "shared", "solar": "shared",
        }}, "assignment_seed": SEED},
        environment_options={"environment_parameters": EnvironmentParameters(
            case_path=str(Path(job["dataset_path"]) / "case.npz"),
            linear_solver=job["linear_solver"], max_iterations=job["max_iterations"],
            tolerance=job["tolerance"], line_mva_limit=job["line_mva_limit"],
        )},
    )


def run(job, progress_path):
    config = training_config(job)
    progress = {"completed_updates": 0, "update_seconds": [], "metrics": [],
                "num_envs": job["num_envs"], "episode_steps": EPISODE_STEPS,
                "devices": [str(device) for device in jax.devices()],
                "backend": jax.default_backend()}
    with build_experiment(config, purpose="training", data_path=job["dataset_path"]) as runtime:
        learner = runtime.learner
        state = learner.initialize(jax.random.PRNGKey(SEED))
        batches = runtime.episode_provider.batches(
            split="train", batch_size=job["num_envs"], seed=SEED, shuffle=True, repeat=True,
        )
        snapshot = batches.snapshot()
        batch = next(batches)
        started = time.perf_counter()
        warmed_state, metrics = learner.update(state, batch.profiles)
        jax.block_until_ready((warmed_state, metrics.metric_values))
        progress["compile_first_update_seconds"] = time.perf_counter() - started
        if not np.all(np.isfinite(np.asarray(metrics.metric_values))):
            raise FloatingPointError("Non-finite compilation-update metrics; invalid physical case.")
        progress["metric_names"] = list(learner.metric_names)
        del warmed_state, metrics, batch
        batches.close()
        batches = runtime.episode_provider.restore_batches(snapshot)
        temporary = progress_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(progress, indent=2) + "\n")
        temporary.replace(progress_path)
        training_started = time.perf_counter()
        try:
            for update in range(job["updates"]):
                started = time.perf_counter()
                batch = next(batches)
                state, metrics = learner.update(state, batch.profiles)
                jax.block_until_ready((state, metrics.metric_values))
                elapsed = time.perf_counter() - started
                metric_values = np.asarray(metrics.metric_values, dtype=np.float64)
                if not np.all(np.isfinite(metric_values)):
                    raise FloatingPointError("Non-finite learner metrics; no valid timing result.")
                progress["update_seconds"].append(elapsed)
                progress["metrics"].append(metric_values.tolist())
                progress["completed_updates"] = update + 1
                temporary.write_text(json.dumps(progress, indent=2) + "\n")
                temporary.replace(progress_path)
                print(f"SAGEflex update {update + 1}/{job['updates']}: {elapsed:.6f}s", flush=True)
            jax.block_until_ready((state, metrics.metric_values))
            progress["train_only_seconds"] = time.perf_counter() - training_started
        finally:
            batches.close()
    progress["status"] = "completed"
    progress["jax_x64"] = bool(jax.config.jax_enable_x64)
    temporary.write_text(json.dumps(progress, indent=2) + "\n")
    temporary.replace(progress_path)


if __name__ == "__main__":
    job_path = Path(sys.argv[1])
    run(json.loads(job_path.read_text()), job_path.with_suffix(".progress.json"))
