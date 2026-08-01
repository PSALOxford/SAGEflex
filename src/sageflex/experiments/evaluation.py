"""Shared evaluation entry used by every command-line surface."""

from __future__ import annotations

import os
from typing import Any

import jax
import jax.numpy as jnp

from sageflex.algorithms.ippo import (
    TRAINER_NAME as IPPO_TRAINER_NAME,
    apply_policy as apply_ippo_policy,
    build_policy_network,
    init_policy_params,
)
from sageflex.algorithms.primal_dual_marl import (
    MARLPolicy,
    TRAINER_NAME as PRIMAL_DUAL_TRAINER_NAME,
    build_type_signature_one_hot,
    get_active_constraint_weights,
    make_critic_obs,
)
from sageflex.algorithms.util import (
    actions_to_env_dict,
    slice_episode_step,
    stack_agent_obs,
)
from sageflex.data.runner_support import build_episode_provider
from sageflex.envs.registry import make_env
from sageflex.envs.device_catalog import build_profile_requirements
from sageflex.envs.logic import DEFAULT_ENV_LOGIC
from sageflex.envs.networks.distribution import DistributionBackend
from sageflex.envs.networks.transmission_distribution import (
    TransmissionDistributionBackend,
)
from sageflex.utils.artifacts import build_artifact_stem, build_run_tag, load_model
from sageflex.utils.evaluate_stateful_episodes import run_independent_evaluation
from sageflex.viz.rollout_viz_tools import animate_rollout, run_and_plot_rollout


OUTPUT_DIR = "outputs"


def _build_primal_policy(
    config: Any,
    env: Any,
    agent_names: tuple[str, ...],
) -> MARLPolicy:
    """Match training's categorical-bin or continuous-action head width."""
    if config.action_type == "discrete":
        action_dim = int(config.action_nbins)
    else:
        action_dim = int(env.action_spaces[agent_names[0]].shape[0])
    return MARLPolicy(
        num_agents=int(env.num_agents),
        action_dim=action_dim,
        action_type=config.action_type,
        init_log_std=config.init_log_std,
        policy_variant=getattr(config, "policy_variant", None),
    )


def _greedy_discrete_actions(logits: jax.Array) -> jax.Array:
    """Return deterministic categorical indices as int32 arrays."""
    return jnp.argmax(logits, axis=-1).astype(jnp.int32)


def run_evaluation(
    config: Any,
    *,
    config_path: str | None = None,
    model_path: str | None = None,
    data_idx: int = 0,
    force_random_policy: bool = False,
) -> None:
    """Evaluate one checkpoint on held-out episodes and plot one rollout."""
    config_label = config_path or "<loaded config>"
    print(f"Config: {config_label}")
    selected_model = "[random init]" if force_random_policy else model_path
    print(f"Model:  {selected_model}")

    env_logic = config.env_kwargs.get("env_logic", DEFAULT_ENV_LOGIC)
    provider = build_episode_provider(
        agent_configs=config.agent_configs,
        profile_requirements=build_profile_requirements(
            config.agent_configs,
            env_logic.device_specs,
            env_logic.agent_spec,
        ),
        profile_data=config.profile_data,
        episode_length=config.episode_length,
        episodes_per_batch=1,
        test_prop=config.test_prop,
        validation_prop=config.validation_prop,
        seed=config.seed,
        purpose="evaluation",
        data_storage=config.data_storage,
    )
    config.episode_provider = provider
    try:
        print(provider.assignment_summary)
        print(
            "Episode data: Grain | "
            f"cache={'hit' if provider.profile_cache_hit else 'built'} | "
            f"storage={provider.data_storage} | "
            f"host_compact={provider.compact_bytes / (1024**2):.2f} MiB | "
            f"accelerator_batch={provider.episode_batch_bytes / (1024**2):.2f} MiB"
        )
        print(f"Profile cache: {provider.profile_cache_path}")
        provider.set_split("test")
        episode_batch = next(iter(provider))

        env = make_env(config, mode="test")
        agent_names = tuple(env.agents)
        num_agents = int(env.num_agents)
        policy_variant = getattr(config, "policy_variant", None)
        if config.algorithm == PRIMAL_DUAL_TRAINER_NAME:
            model = _build_primal_policy(config, env, agent_names)
            run_tag = build_run_tag(
                config.env_name,
                num_agents,
                get_active_constraint_weights(config),
                artifact_tag=getattr(config, "artifact_tag", None),
            )
        elif config.algorithm == IPPO_TRAINER_NAME:
            config.num_agents = num_agents
            config.action_dim = int(
                env.action_spaces[agent_names[0]].shape[0]
            )
            model = build_policy_network(config, env)
            run_tag = build_run_tag(
                config.env_name,
                num_agents,
                dict(getattr(config, "constraint_coeffs", {})),
                artifact_tag=getattr(config, "artifact_tag", None),
            )
        else:
            raise ValueError(
                f"Unsupported algorithm={config.algorithm!r}. Expected one of "
                f"{PRIMAL_DUAL_TRAINER_NAME!r} or {IPPO_TRAINER_NAME!r}."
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
            device_type_one_hot, _ = build_type_signature_one_hot(
                agent_type_signatures
            )
            initial_steps = slice_episode_step(episode_batch, 0)
            first_episode_step = jax.tree.map(
                lambda values: values[0],
                initial_steps,
            )
            _, dummy_time_step = env.reset(
                jax.random.PRNGKey(config.seed),
                episode_step=first_episode_step,
            )
            dummy_obs_stack = stack_agent_obs(
                dummy_time_step.observations,
                agent_names,
            )
            dummy_critic_obs = make_critic_obs(
                dummy_obs_stack,
                dummy_time_step.global_observation,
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

        if force_random_policy:
            params = params_template
            eval_artifact_stem = f"random_{artifact_stem}"
            print("Using randomly-initialised params.")
        else:
            resolved_model_path = model_path or os.path.join(
                output_dir,
                "checkpoints",
                f"{artifact_stem}.msgpack",
            )
            if not os.path.exists(resolved_model_path):
                raise FileNotFoundError(
                    f"Model not found: {resolved_model_path}\n"
                    f"Run `sageflex train {config_label}` first."
                )
            print(f"Model:  {resolved_model_path}")
            params = load_model(resolved_model_path, params_template)
            eval_artifact_stem = artifact_stem
            print("Model loaded.")

        is_discrete = config.action_type == "discrete"

        def action_fn(time_step, state, key):
            del state
            key, subkey = jax.random.split(key)
            obs_stack = stack_agent_obs(time_step.observations, agent_names)
            if config.algorithm == PRIMAL_DUAL_TRAINER_NAME:
                critic_obs = make_critic_obs(
                    obs_stack,
                    time_step.global_observation,
                    policy_variant,
                    device_type_one_hot,
                )
                if is_discrete:
                    logits, _ = model.apply(params, obs_stack, critic_obs)
                    # Categorical policies emit one scalar action per agent;
                    # the environment boundary expects vectors with shape (A, 1).
                    actions = _greedy_discrete_actions(logits)[:, None]
                else:
                    action_means, _, _ = model.apply(
                        params,
                        obs_stack,
                        critic_obs,
                    )
                    actions = jnp.clip(action_means, -1.0, 1.0)
            else:
                policy_out = apply_ippo_policy(model, params, obs_stack)
                if is_discrete:
                    # Logits have shape (A, action_dim, action_nbins).
                    actions = _greedy_discrete_actions(policy_out[0])
                else:
                    actions = jnp.clip(policy_out[0], -1.0, 1.0)
            return actions_to_env_dict(agent_names, actions), subkey

        print("\nRunning independent held-out evaluation...")
        eval_prefix = os.path.join(
            results_dir,
            f"independent_eval_{eval_artifact_stem}",
        )
        eval_result = run_independent_evaluation(
            env=env,
            action_fn=action_fn,
            key=jax.random.PRNGKey(config.seed + 12345),
            num_days=provider.get_split_episode_count("test"),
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
            if global_name:
                global_parts.append(
                    f"{global_name}Freq: "
                    f"{summary['global_step_violation_frequency']:.4f} | "
                    f"{global_name}Mag: "
                    f"{summary['global_violation_magnitude']:.4f}"
                )
            else:
                global_parts.append("Global constraints: none")
        print(
            "Evaluation summary | "
            + " | ".join(global_parts)
            + " | "
            f"EndFreq: {summary['end_state_violation_frequency']:.4f} | "
            f"EndMag: {summary['end_state_violation_magnitude']:.4f} | "
            f"MeanDailyCost: {summary['mean_daily_cost']:.4f}"
        )

        if num_agents <= 10:
            rollout_path = os.path.join(
                figures_dir,
                f"{eval_artifact_stem}_rollout_day{data_idx}.png",
            )
            rollout = run_and_plot_rollout(
                env,
                action_fn,
                key=jax.random.PRNGKey(config.seed),
                data_idx=data_idx,
                save_path=rollout_path,
            )
            if isinstance(
                env.network_backend,
                (DistributionBackend, TransmissionDistributionBackend),
            ):
                animation_path = os.path.join(
                    figures_dir,
                    f"{eval_artifact_stem}_rollout_day{data_idx}.mp4",
                )
                animate_rollout(
                    env,
                    rollout,
                    data_idx=data_idx,
                    save_path=animation_path,
                )
    finally:
        provider.close()
