#!/usr/bin/env python3
"""
Evaluation runner: loads a trained model, runs consecutive-day evaluation, and plots a rollout.

Usage:
    uv run src/test.py --config conf/ippo_hems_smoke_2node.py --model outputs/rl/checkpoints/<stem>.msgpack
e.g.
    uv run src/test.py --config conf/prdl_mappo_het_ieee13.py --data-path path/to/data/ --model outputs/rl/checkpoints/<stem>.msgpack
Use `--validation full` to restore the slower row-by-row schema scan, or
`--validation none` to skip timeseries validation entirely.
`--episode-provider grain` skips raw CSV validation and uses the artifact
manifest instead.
"""

import argparse
import os
import time
from pathlib import Path

import jax
import jax.numpy as jnp

from sageflex.algorithms.ippo import (
    TRAINER_NAME as IPPO_TRAINER_NAME,
    apply_policy as apply_ippo_policy,
    build_policy_network,
    init_policy_params,
)
from sageflex.algorithms.primal_dual_marl import (
    actions_to_env_dict,
    MARLPolicy,
    TRAINER_NAME as PRIMAL_DUAL_TRAINER_NAME,
    build_type_signature_one_hot,
    get_active_constraint_weights,
    make_critic_obs,
    stack_agent_obs,
)
from sageflex.data.runner_support import build_episode_provider, resolve_validation_mode
from sageflex.data.validation.validator import (
    ValidationReport,
    validate_dataset,
    validate_manifest_schema,
)
from sageflex.envs import make_training_env
from sageflex.utils.artifacts import build_artifact_stem, build_run_tag, load_model
from sageflex.utils.config_loader import load_config
from sageflex.utils.evaluate_consecutive_days import run_consecutive_evaluation
from sageflex.viz.rollout_viz_tools import animate_rollout, run_and_plot_rollout

OUTPUT_DIR = "outputs"


def main():
    parser = argparse.ArgumentParser(description="SAGEflex MARL Evaluation")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to Python config file used for training",
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        required=True,
        help="Path to directory containing training and evaluation data.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Path to saved model .msgpack (default: auto-derived from config)",
    )
    parser.add_argument(
        "--data-idx",
        type=int,
        default=0,
        help="Test day index for rollout plot (default: 0)",
    )
    parser.add_argument(
        "--force_random_policy",
        action="store_true",
        help="Skip loading checkpoint; evaluate randomly-initialised weights as baseline",
    )
    parser.add_argument(
        "--validation",
        type=str,
        choices=("none", "basic", "full"),
        default="basic",
        help=(
            "Validation mode for the dataset: "
            "'none' skips timeseries validation and only loads the manifest, "
            "'basic' runs the fast vectorized checks, and "
            "'full' adds the slow row-by-row schema scan."
        ),
    )
    parser.add_argument(
        "--episode-provider",
        type=str,
        choices=("inmemory", "grain"),
        default="inmemory",
        help=(
            "Episode provider backend. "
            "'inmemory' reads the canonical dataset into RAM; "
            "'grain' reads from artifacts built via src/sageflex/data/build_training_store.py."
        ),
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        required=False,
        default=None,
        help=(
            "Optional path to artifacts directory for grain provider. "
            "Defaults to <data-path>/artifacts or manifest-declared artifacts path."
        ),
    )
    args = parser.parse_args()
    effective_validation = resolve_validation_mode(
        args.validation, args.episode_provider
    )

    config = load_config(args.config)
    print(f"Config: {args.config}")
    print(f"Model:  {'[random init]' if args.force_random_policy else args.model}")

    num_devices = sum(
        len(agent_cfg.get("devices", [])) for agent_cfg in config.agent_configs
    )
    if args.episode_provider == "grain":
        if args.validation == "none":
            print(
                "Skipping raw CSV validation because --episode-provider grain "
                "uses artifact-backed .npy data. The Grain provider validates "
                "the artifacts manifest instead."
            )
        else:
            print(
                f"Overriding --validation {args.validation!r} to 'none' because "
                "--episode-provider grain uses artifact-backed .npy data. The "
                "Grain provider validates the artifacts manifest instead."
            )
        config.episode_provider = build_episode_provider(
            provider_name="grain",
            data_path=args.data_path,
            episodes_per_batch=config.episodes_per_batch,
            num_devices=num_devices,
            episode_length=None,
            artifacts_dir=args.artifacts_dir,
        )
        manifest = config.episode_provider.manifest
    else:
        # Validate timeseries data before testing
        if effective_validation != "none":
            print(
                f"Validating timeseries data at {args.data_path} "
                f"with {effective_validation} validation..."
            )
            val_t0 = time.perf_counter()
            report = validate_dataset(
                args.data_path,
                agent_configs=config.agent_configs,
                full_validate=effective_validation == "full",
            )
            val_secs = time.perf_counter() - val_t0
            if report.ok:
                print(f"Dataset validation passed. ({val_secs:.2f}s)")
                if report.warnings:
                    print("Validation warnings:")
                    for warning in report.warnings:
                        print(f"  - {warning}")
            else:
                print(f"Dataset validation failed after {val_secs:.2f}s with errors:")
                for error in report.errors:
                    print(f"  - {error}")
                raise ValueError(
                    "Dataset validation failed. Please fix the errors and try again."
                )
        else:
            print(
                "Skipping timeseries data validation as per --validation none "
                "(not recommended)"
            )
            print("Still validating manifest.json schema...")
            report = ValidationReport()
            manifest_path = args.data_path / "manifest.json"

            if not manifest_path.is_file():
                raise FileNotFoundError(f"Manifest file not found at {manifest_path}")

            with manifest_path.open("r", encoding="utf-8") as f:
                import json

                manifest_dict = json.load(f)

            validate_manifest_schema(report=report, manifest=manifest_dict)

            if report.errors:
                print("Manifest validation failed with errors:")
                for error in report.errors:
                    print(f"  - {error}")
                raise ValueError(
                    "Manifest validation failed. Please fix the errors and try again."
                )
            else:
                print("Manifest validation passed.")

        manifest = report.manifest
        config.episode_provider = build_episode_provider(
            provider_name="inmemory",
            data_path=args.data_path,
            episodes_per_batch=config.episodes_per_batch,
            num_devices=num_devices,
            episode_length=int(manifest["episode_length"]),
        )

    provider = config.episode_provider
    provider.episodes_per_batch = int(config.episodes_per_batch)
    if hasattr(provider, "configure_splits"):
        provider.configure_splits(
            test_prop=float(config.test_prop),
            validation_prop=float(getattr(config, "validation_prop", 0.0)),
        )
    provider.set_split("test")
    try:
        episode_batch = next(iter(provider))
    except StopIteration as exc:
        raise ValueError(
            "The configured test split does not contain any complete episodes."
        ) from exc

    env = make_training_env(config, mode="test")
    env.set_active_episode_batch(episode_batch)
    agent_names = tuple(env.agents)
    num_agents = int(env.num_agents)
    policy_variant = getattr(config, "policy_variant", None)
    if config.algorithm == PRIMAL_DUAL_TRAINER_NAME:
        action_dims = tuple(int(env.action_spaces[a].shape[0]) for a in agent_names)
        action_dim = action_dims[0]
        model = MARLPolicy(
            num_agents=num_agents,
            action_dim=action_dim,
            action_type=config.action_type,
            init_log_std=config.init_log_std,
            policy_variant=policy_variant,
        )
        artifact_network_name = getattr(config, "env_name", None) or config.network_name
        run_tag = build_run_tag(
            artifact_network_name,
            num_agents,
            get_active_constraint_weights(config),
            artifact_tag=getattr(config, "artifact_tag", None),
        )
    elif config.algorithm == IPPO_TRAINER_NAME:
        config.num_agents = num_agents
        config.action_dim = int(env.action_spaces[agent_names[0]].shape[0])
        model = build_policy_network(config, env)
        artifact_network_name = getattr(config, "env_name", None) or config.network_name
        run_tag = build_run_tag(
            artifact_network_name,
            num_agents,
            dict(getattr(config, "constraint_coeffs", {})),
            artifact_tag=getattr(config, "artifact_tag", None),
        )
    else:
        raise ValueError(
            f"Unsupported algorithm={config.algorithm!r}. "
            f"Expected one of {PRIMAL_DUAL_TRAINER_NAME!r} or {IPPO_TRAINER_NAME!r}."
        )

    artifact_stem = build_artifact_stem(
        config.algorithm,
        config.action_type,
        run_tag,
        policy_variant=policy_variant,
    )
    output_dir = os.path.join(OUTPUT_DIR, config.algorithm_dir)
    figures_dir = os.path.join(output_dir, "figures")
    results_dir = os.path.join(output_dir, "results")
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    if config.algorithm == PRIMAL_DUAL_TRAINER_NAME:
        agent_type_signatures = tuple(env.agent_types_list)
        device_type_one_hot, _ = build_type_signature_one_hot(agent_type_signatures)
        dummy_obs, _ = env.reset(jax.random.PRNGKey(config.seed))
        dummy_obs_stack = stack_agent_obs(dummy_obs, agent_names)
        dummy_critic_obs = make_critic_obs(
            dummy_obs_stack,
            policy_variant,
            device_type_one_hot,
        )
        params_template = model.init(
            jax.random.PRNGKey(0),
            dummy_obs_stack,
            dummy_critic_obs,
        )
    else:
        device_type_one_hot = None
        params_template = init_policy_params(
            model,
            config,
            env,
            jax.random.PRNGKey(0),
            episode_batch,
        )

    if args.force_random_policy:
        params = params_template
        eval_artifact_stem = f"random_{artifact_stem}"
        print("Using randomly-initialised params.")
    else:
        model_path = args.model or os.path.join(
            output_dir, "checkpoints", f"{artifact_stem}.msgpack"
        )
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model not found: {model_path}\nRun train.py first."
            )
        print(f"Model:  {model_path}")
        params = load_model(model_path, params_template)
        eval_artifact_stem = artifact_stem
        print("Model loaded.")

    is_discrete = config.action_type == "discrete"

    def action_fn(obs, state, key):
        del state
        key, subkey = jax.random.split(key)
        obs_stack = stack_agent_obs(obs, agent_names)
        if config.algorithm == PRIMAL_DUAL_TRAINER_NAME:
            critic_obs = make_critic_obs(obs_stack, policy_variant, device_type_one_hot)
            if is_discrete:
                logits, _ = model.apply(params, obs_stack, critic_obs)
                actions = jnp.argmax(logits, axis=-1)
            else:
                action_means, _, _ = model.apply(params, obs_stack, critic_obs)
                actions = jnp.clip(action_means, -1.0, 1.0)
        else:
            policy_out = apply_ippo_policy(model, params, obs_stack)
            if is_discrete:
                logits = policy_out[0]  # (num_agents, action_dim, action_nbins)
                actions = jnp.argmax(logits, axis=-1)
            else:
                action_means = policy_out[0]
                actions = jnp.clip(action_means, -1.0, 1.0)
        return actions_to_env_dict(agent_names, actions), subkey

    # Consecutive evaluation
    print("\nRunning consecutive evaluation...")
    eval_prefix = os.path.join(results_dir, f"consecutive_eval_{eval_artifact_stem}")
    eval_result = run_consecutive_evaluation(
        env=env,
        action_fn=action_fn,
        key=jax.random.PRNGKey(config.seed + 12345),
        num_days=int(episode_batch["demand"].shape[0]),
        start_day=0,
        save_prefix=eval_prefix,
    )
    summary = eval_result["summary_metrics"]
    global_parts = []
    for global_name in getattr(env, "global_constraint_names", ()):
        freq_key = f"{global_name}_step_violation_frequency"
        mag_key = f"{global_name}_violation_magnitude"
        if freq_key in summary and mag_key in summary:
            global_parts.append(
                f"{global_name}Freq: {summary[freq_key]:.4f} | "
                f"{global_name}Mag: {summary[mag_key]:.4f}"
            )
    if not global_parts:
        global_name = str(summary["global_constraint_name"])
        global_parts.append(
            f"{global_name}Freq: {summary['global_step_violation_frequency']:.4f} | "
            f"{global_name}Mag: {summary['global_violation_magnitude']:.4f}"
        )
    print(
        "Evaluation summary | "
        + " | ".join(global_parts)
        + " | "
        f"EndFreq: {summary['end_state_violation_frequency']:.4f} | "
        f"EndMag: {summary['end_state_violation_magnitude']:.4f} | "
        f"MeanDailyCost: {summary['mean_daily_cost']:.4f}"
    )

    # Rollout plot
    if num_agents <= 10:
        rollout_path = os.path.join(
            figures_dir, f"{eval_artifact_stem}_rollout_day{args.data_idx}.png"
        )
        rollout = run_and_plot_rollout(
            env,
            action_fn,
            key=jax.random.PRNGKey(config.seed),
            data_idx=args.data_idx,
            save_path=rollout_path,
        )
        if hasattr(env, "network") and hasattr(env.network, "pf_model"):
            animation_path = os.path.join(
                figures_dir,
                f"{eval_artifact_stem}_rollout_day{args.data_idx}.mp4",
            )
            animate_rollout(
                env,
                rollout,
                data_idx=args.data_idx,
                save_path=animation_path,
            )


if __name__ == "__main__":
    main()
