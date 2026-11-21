"""Compare complete learner updates and held-out policies with matched direct AC solvers."""

from dataclasses import asdict, replace
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time

import jax
import numpy as np

from sageflex import build_experiment
from sageflex.algorithms import gradmap, ippo
from sageflex.envs import DistNetEnv
from sageflex.envs.distnet_env import EnvironmentParameters as DistributionParameters
from sageflex.evaluation.policy import evaluate_policy

from benchmarks.case_study_1.transnet_env import EnvironmentParameters as TransmissionParameters, TransNetEnv

ROOT = Path(__file__).resolve().parents[2]
SOLVERS = {"native_gpu": "native_lu", "cudss_gpu": "spineax_cudss", "klu_cpu": "sparsax_klu"}


def battery_fleet(count):
    """Build the direct transmission and battery-only distribution populations."""
    capacities = (8., 9., 7.5, 8.5, 10.)
    powers = (3.5, 4., 3.2, 3.7, 4.4)
    agents = []
    for index in range(count):
        capacity = capacities[index % len(capacities)]
        agents.append(dict(agent_name=f"battery_{index}", devices=[
            dict(type="battery", device_name="battery", capacity=capacity,
                 max_power=powers[index % len(powers)], end_soc_target=0.5 * capacity),
            dict(type="demand", device_name="demand", peak_power_kW=4.),
            dict(type="solar", device_name="solar", peak_power_kW=3.),
        ]))
    return agents


def config_for(job):
    """Use the same learning problem and physical fleet for every solver."""
    is_distribution = job["environment"] == "DistNetEnv"
    solver = SOLVERS[job["method"]]
    assignment = {"agents": "shared", "devices": {"demand": "sample_with_replacement", "solar": "shared"}}
    penalties = {"soc_step": 50., "soc_end": 50.}
    data_path, test_fraction = "distnet", .1
    if job.get("fleet") == "ieee123_mixed":
        from conf.distnet.prdl_gradmap_ieee123 import config as ieee123

        agents = ieee123["agent_configs"]
        assert is_distribution and len(agents) == job["agents"]
        parameters = replace(ieee123["environment_options"]["environment_parameters"],
                             distribution_linear_solver=solver)
        assignment = ieee123["profile_assignments"]["assignment"]
        data_path, test_fraction = ieee123["data_path"], ieee123["test_fraction"]
        penalties.update(temp_step=50., temp_end=50., gen_ramp=50., voltage=50.)
    elif is_distribution:
        agents = battery_fleet(job["agents"])
        parameters = DistributionParameters(
            feeder_base_load_scale=0.2, distribution_power_flow="implicit_zbus",
            distribution_linear_solver=solver, distribution_derivative="implicit",
        )
        assignment["network"] = {"distribution_demand": "shared"}
        penalties["voltage"] = 50.
    else:
        agents = battery_fleet(job["agents"])
        parameters = TransmissionParameters(case_path=job["case_path"], linear_solver=solver,
                                            max_iterations=100, tolerance=1e-5)
        penalties.update(transmission_voltage=50., transmission_lineflow=50.)
    common = dict(
        environment=DistNetEnv if is_distribution else TransNetEnv, network_name=job["network"],
        data_path=data_path, action_type="continuous", seed=job["seed"],
        training_episode_order_seed=job["order_seed"], evaluation_seed=job["evaluation_seed"],
        hours=24., dt=0.25, num_parallel_envs=job["envs"], steps_per_environment_per_update=96,
        training_updates=job["updates"], agent_configs=agents, hidden_dims=tuple(job.get("hidden_dims", (32, 32))),
        activation="tanh", tracking_mode="disabled", selection_strategy="final", test_fraction=test_fraction,
        validation_fraction=0., validation_seeds=(), evaluation_batch_size=min(job["envs"], job.get("evaluation_days", job["envs"])),
        profile_assignments={"assignment": assignment, "assignment_seed": 42},
        constraint_penalties=penalties, environment_options={
            "network_seed": 42, "environment_parameters": parameters,
        },
    )
    if job["algorithm"] == "IPPO":
        return ippo.TrainingConfig(algorithm=ippo.IPPO, learning_rate=3e-4, ppo_epochs=4,
                                   num_minibatches=job.get("ppo_minibatches", 1), anneal_learning_rate=False, **common)
    return gradmap.TrainingConfig(algorithm=gradmap.GRADMAP, proximal_updates=8,
                                 checkpoint_environment_step=job.get("checkpoint_environment_step", False), **common)


def save(path, report):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def run(job):
    folder = Path(job["output"])
    folder.mkdir(exist_ok=True, parents=True)
    out = folder / "result.json"
    config = config_for(job)
    backend = jax.default_backend()
    assert backend == ("cpu" if job["method"] == "klu_cpu" else "gpu")
    dataset = ROOT / "data" / config.data_path
    report = dict(job=job, phase="setup", device=jax.devices()[0].device_kind, backend=backend,
                  affinity=sorted(os.sched_getaffinity(0)), jax=jax.__version__,
                  driver_sha256=sha256(Path(__file__).read_bytes()).hexdigest(), updates=[],
                  policy_hashes={}, evaluation={}, dataset=config.data_path,
                  episode_steps=config.steps_per_environment_per_update, hidden_dims=list(config.hidden_dims),
                  launch_options={k: os.environ.get(k) for k in ("TF_GPU_ALLOCATOR", "XLA_PYTHON_CLIENT_ALLOCATOR",
                      "XLA_PYTHON_CLIENT_PREALLOCATE", "XLA_PYTHON_CLIENT_MEM_FRACTION", "XLA_FLAGS", "SPARSAX_NUM_THREADS")})
    save(out, report)
    start = time.perf_counter()
    with build_experiment(config, purpose="training", data_path=dataset) as runtime:
        provider = runtime.episode_provider
        report["dataset_sha256"] = provider.dataset_identity.content_sha256
        report["train_ids"] = list(provider.get_split_episode_ids("train"))
        learner = runtime.learner
        state = jax.block_until_ready(learner.initialize(jax.random.PRNGKey(job["seed"])))
        initial = learner.export_policy(state, runtime.environment_metadata)
        report["policy_hashes"]["initial"] = sha256(initial.parameter_bytes).hexdigest()
        report["setup_s"] = time.perf_counter() - start
        report["metric_names"] = list(learner.metric_names)
        report["phase"] = "training"
        save(out, report)
        batches = provider.batches(split="train", batch_size=job["envs"], seed=job["order_seed"],
                                  shuffle=True, repeat=True)
        try:
            for index in range(job["updates"]):
                start = time.perf_counter()
                batch = next(batches)
                supplied = time.perf_counter()
                state, metrics = learner.update(state, batch.profiles)
                jax.block_until_ready((state, metrics.metric_values))
                end = time.perf_counter()
                observed = np.asarray(metrics.metric_values, dtype=np.float64)
                if not np.all(np.isfinite(observed)):
                    raise FloatingPointError(f"Nonfinite training metrics in update {index + 1}: {observed}")
                report["updates"].append(dict(episodes=[m.source_block_id for m in batch.metadata],
                                              input_s=supplied-start, update_s=end-supplied,
                                              end_to_end_s=end-start, metrics=observed.tolist()))
                save(out, report)
        finally:
            batches.close()
        final = learner.export_policy(state, runtime.environment_metadata)
        report["policy_hashes"]["final"] = sha256(final.parameter_bytes).hexdigest()
        (folder / "final-policy.msgpack").write_bytes(final.parameter_bytes)
    report["phase"] = "evaluation"
    save(out, report)
    with build_experiment(config, purpose="evaluation", data_path=dataset) as runtime:
        provider = runtime.episode_provider
        report["test_ids"] = list(provider.get_split_episode_ids("test"))
        count = min(job["evaluation_days"], len(report["test_ids"]))
        def test_days():
            yield provider.contiguous(split="test", start=0, count=count)
        for stage, artifact in (("initial", initial), ("final", final)):
            policy = config.algorithm.load_policy(artifact, runtime.environment_metadata)
            evaluation = evaluate_policy(runtime.environment, policy, test_days,
                evaluation_seeds=(job["evaluation_seed"],), deterministic=True,
                constraint_mode=config.constraint_mode, constraint_penalties=config.constraint_penalties,
                batch_size=config.evaluation_batch_size)
            report["evaluation"][stage] = dict(aggregate=asdict(evaluation.aggregate),
                                               episodes=[asdict(e) for e in evaluation.per_seed[0].episodes],
                                               wall_s=evaluation.wall_time_seconds)
            save(out, report)
    report["phase"] = "complete"
    save(out, report)


if __name__ == "__main__":
    run(json.loads(Path(sys.argv[1]).read_text()))
