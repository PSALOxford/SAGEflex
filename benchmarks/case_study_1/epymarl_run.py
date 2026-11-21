"""Time completed EPyMARL updates without modifying its source checkout."""

import json
import math
from importlib.metadata import version
from pathlib import Path
import runpy
import sys
import time

from gymnasium.envs.registration import register
from pandapower.auxiliary import NUMBA_INSTALLED
import torch

from benchmarks.case_study_1.transnet_common import EPISODE_STEPS, HIDDEN_DIMS, PPO_EPOCHS, SEED


def run(job_path):
    job = json.loads(job_path.read_text())
    if not NUMBA_INSTALLED:
        raise RuntimeError("The declared CPU reference requires pandapower's Numba kernels.")
    progress_path = job_path.with_suffix(".progress.json")
    temporary = progress_path.with_suffix(".tmp")
    epymarl_source = Path(job["epymarl_source"]) / "src"
    sys.path.insert(0, str(epymarl_source))
    register(id="CS1TransNet-v0", entry_point="benchmarks.case_study_1.transnet_ep_env:TransNetBatteryEnv", kwargs={
        "dataset_path": job["dataset_path"], "n_agents": job["num_agents"],
        "capacity_scaler": job["capacity_scaler"], "line_mva_limit": job["line_mva_limit"],
        "max_iterations": job["max_iterations"], "tolerance": job["tolerance"],
        "progress_dir": job["env_step_progress_dir"],
        "prepared_power_flow": job["prepared_power_flow"],
    })
    torch.set_num_threads(1)
    from runners.parallel_runner import ParallelRunner
    from learners.ppo_learner import PPOLearner

    original_rollout, original_train = ParallelRunner.run, PPOLearner.train
    progress = {"completed_updates": 0, "update_seconds": [],
                "num_envs": job["num_envs"], "episode_steps": EPISODE_STEPS,
                "torch_threads": torch.get_num_threads(), "python": sys.version,
                "environment_processes": job["num_envs"],
                "prepared_power_flow": job["prepared_power_flow"],
                "environment_worker_pid_history": [],
                "packages": {name: version(name) for name in
                             ("torch", "pandapower", "numba", "llvmlite", "numpy", "scipy", "gymnasium", "sacred")},
                "learning_metrics": []}
    started = None

    def timed_rollout(runner, test_mode=False):
        nonlocal started
        # CS1 measures training only; upstream otherwise evaluates after update1.
        if test_mode:
            return None
        progress["environment_worker_pids"] = [worker.pid for worker in runner.ps]
        progress["environment_worker_pid_history"].append(progress["environment_worker_pids"])
        temporary.write_text(json.dumps(progress, indent=2) + "\n")
        temporary.replace(progress_path)
        started = time.perf_counter()
        return original_rollout(runner, test_mode=test_mode)

    def timed_train(learner, batch, t_env, episode_num):
        original_train(learner, batch, t_env, episode_num)
        elapsed = time.perf_counter() - started
        learning_metrics = {name: float(learner.logger.stats[name][-1][1]) for name in
                            ("critic_loss", "critic_grad_norm", "pg_loss", "agent_grad_norm")}
        if not all(math.isfinite(scalar) for scalar in learning_metrics.values()):
            raise FloatingPointError("Non-finite EPyMARL learner metrics; no valid timing result.")
        progress["update_seconds"].append(elapsed)
        progress["learning_metrics"].append(learning_metrics)
        progress["completed_updates"] += 1
        temporary.write_text(json.dumps(progress, indent=2) + "\n")
        temporary.replace(progress_path)
        print(f"CS1 EPyMARL completed update {progress['completed_updates']}: {elapsed:.6f}s", flush=True)

    ParallelRunner.run, PPOLearner.train = timed_rollout, timed_train
    temporary.write_text(json.dumps(progress, indent=2) + "\n")
    temporary.replace(progress_path)
    num_envs = job["num_envs"]
    transitions_per_update = num_envs * EPISODE_STEPS
    arguments = [
        "--config=ippo_ns", "--env-config=gymma", "with",
        "env_args.key=CS1TransNet-v0", f"env_args.time_limit={EPISODE_STEPS}",
        f"seed={SEED}", f"t_max={job['updates'] * transitions_per_update - 1}",
        "runner=parallel", f"batch_size_run={num_envs}", f"buffer_size={num_envs}",
        f"batch_size={num_envs}", "lr=0.0003", "gamma=0.9999", "eps_clip=0.2",
        "entropy_coef=0.002", f"epochs={PPO_EPOCHS}", "q_nstep=5",
        f"hidden_dim={HIDDEN_DIMS[0]}", "grad_norm_clip=0.5",
        "target_update_interval_or_tau=0.01", "use_rnn=False", "obs_agent_id=False",
        "obs_last_action=False", "standardise_rewards=False", "standardise_returns=False",
        "common_reward=False", "test_interval=999999999", "test_nepisode=10",
        f"runner_log_interval={transitions_per_update}",
        f"learner_log_interval={transitions_per_update}",
        "use_wandb=False", "use_cuda=False", "save_model=False", "checkpoint_path=''",
        f"local_results_path={job['epymarl_results_path']}",
    ]
    sys.argv = [str(epymarl_source / "main.py"), *arguments]
    runpy.run_path(str(epymarl_source / "main.py"), run_name="__main__")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
