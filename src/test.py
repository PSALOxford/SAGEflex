#!/usr/bin/env python3
"""
Evaluation runner: loads a trained model, runs consecutive-day evaluation, and plots a rollout.

Usage:
    uv run src/test.py --config conf/mappo_het_ieee13.py --model outputs/rl/checkpoints/<stem>.msgpack
"""

import argparse
import importlib.util
import os
from dataclasses import fields

import jax
import jax.numpy as jnp

from sageflex.algorithms.primal_dual_marl import (
    MARLPolicy,
    TrainingConfig,
    build_type_signature_one_hot,
    make_critic_obs,
    stack_agent_obs,
    actions_to_env_dict,
)
from sageflex.envs.distnet_env import DistNetEnv
from sageflex.utils.artifacts import build_artifact_stem, build_run_tag, load_model
from sageflex.utils.evaluate_consecutive_days import run_consecutive_evaluation
from sageflex.viz.rollout_viz_tools import run_and_plot_rollout

OUTPUT_DIR = "outputs"


def load_config(config_path: str) -> TrainingConfig:
    spec = importlib.util.spec_from_file_location("cfg", config_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    config = TrainingConfig()
    field_names = {f.name for f in fields(TrainingConfig)}
    for k, v in mod.config.items():
        if k in field_names:
            setattr(config, k, v)

    if config.agent_configs is None:
        raise ValueError("config.agent_configs must be provided.")
    config.num_agents = len(config.agent_configs)
    return config


def main():
    parser = argparse.ArgumentParser(description="SAGEflex MARL Evaluation")
    parser.add_argument("--config", type=str, required=True,
                        help="Path to Python config file used for training")
    parser.add_argument("--model", type=str, default=None,
                        help="Path to saved model .msgpack (default: auto-derived from config)")
    parser.add_argument("--data-idx", type=int, default=0,
                        help="Test day index for rollout plot (default: 0)")
    args = parser.parse_args()

    config = load_config(args.config)
    print(f"Config: {args.config}")
    print(f"Model:  {args.model}")

    env = DistNetEnv(
        agent_configs=config.agent_configs,
        mode="test",
        network_name=config.network_name,
        data_size=config.data_size,
        test_prop=config.test_prop,
        action_type=config.action_type,
    )

    agent_names = tuple(env.agents)
    num_agents = int(env.num_agents)
    action_dims = tuple(int(env.action_spaces[a].shape[0]) for a in agent_names)
    action_dim = action_dims[0]
    algorithm = config.algorithm

    model = MARLPolicy(
        num_agents=num_agents,
        action_dim=action_dim,
        action_type=config.action_type,
        init_log_std=config.init_log_std,
        algorithm=algorithm,
    )

    run_tag = build_run_tag(config.network_name, num_agents, config.constraint_lrs)
    artifact_stem = build_artifact_stem(algorithm, config.action_type, run_tag)
    output_dir = os.path.join(OUTPUT_DIR, config.algorithm_dir)
    figures_dir = os.path.join(output_dir, "figures")
    results_dir = os.path.join(output_dir, "results")
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    model_path = args.model or os.path.join(output_dir, "checkpoints", f"{artifact_stem}.msgpack")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}\nRun train.py first.")
    print(f"Model:  {model_path}")

    agent_type_signatures = tuple(env.agent_types_list)
    device_type_one_hot, _ = build_type_signature_one_hot(agent_type_signatures)

    dummy_obs, _ = env.reset(jax.random.PRNGKey(config.seed))
    dummy_obs_stack = stack_agent_obs(dummy_obs, agent_names)
    dummy_critic_obs = make_critic_obs(dummy_obs_stack, algorithm, device_type_one_hot)
    params_template = model.init(jax.random.PRNGKey(0), dummy_obs_stack, dummy_critic_obs)
    params = load_model(model_path, params_template)
    print("Model loaded.")

    is_discrete = config.action_type == "discrete"

    def action_fn(obs, state, key):
        del state
        key, subkey = jax.random.split(key)
        obs_stack = stack_agent_obs(obs, agent_names)
        critic_obs = make_critic_obs(obs_stack, algorithm, device_type_one_hot)
        if is_discrete:
            logits, _ = model.apply(params, obs_stack, critic_obs)
            actions = jnp.argmax(logits, axis=-1)
        else:
            action_means, _, _ = model.apply(params, obs_stack, critic_obs)
            actions = jnp.clip(action_means, -1.0, 1.0)
        return actions_to_env_dict(agent_names, actions), subkey

    # Consecutive evaluation
    print("\nRunning consecutive evaluation...")
    eval_prefix = os.path.join(results_dir, f"consecutive_eval_{artifact_stem}")
    eval_result = run_consecutive_evaluation(
        env=env,
        action_fn=action_fn,
        key=jax.random.PRNGKey(config.seed + 12345),
        num_days=int(env.data_size_eff),
        start_day=0,
        save_prefix=eval_prefix,
    )
    summary = eval_result["summary_metrics"]
    print(
        "Evaluation summary | "
        f"VoltageFreq: {summary['voltage_step_violation_frequency']:.4f} | "
        f"VoltageMag: {summary['voltage_violation_magnitude']:.4f} | "
        f"EndFreq: {summary['end_state_violation_frequency']:.4f} | "
        f"EndMag: {summary['end_state_violation_magnitude']:.4f} | "
        f"MeanDailyCost: {summary['mean_daily_cost']:.4f}"
    )

    # Rollout plot
    if num_agents <= 10:
        rollout_path = os.path.join(figures_dir, f"{artifact_stem}_rollout_day{args.data_idx}.png")
        run_and_plot_rollout(
            env, action_fn,
            key=jax.random.PRNGKey(config.seed),
            data_idx=args.data_idx,
            save_path=rollout_path,
        )


if __name__ == "__main__":
    main()
