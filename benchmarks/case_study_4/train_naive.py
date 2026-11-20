"""Replay zero controls with the same reset and physics keys as training."""

import jax
import jax.numpy as jnp

from benchmarks.case_study_4.fixed_actions import FixedPolicy
from sageflex.algorithm_tools.rollout import slice_episode_step
from sageflex.evaluation.rollouts import scan_policy_episode


def naive_training_rollout(env):
    """Return float32 episode cost and diagnostics through the core scan."""
    policy = FixedPolicy(jnp.zeros(env.num_action_components, dtype=jnp.float32), None)

    def record(previous, current, time_step, actions, telemetry):
        return dict(
            cost=jnp.sum(time_step.costs.raw_agent) + time_step.costs.raw_global_extra,
            converged=telemetry["network_solver_converged"],
            residual=telemetry["network_solver_residual"],
            terminated=time_step.terminated, truncated=time_step.truncated,
        )

    @jax.jit
    def rollout(profiles, reset_key, step_keys):
        state, time_step = env.reset_env(reset_key, slice_episode_step(profiles, 0))
        _, (active, records) = scan_policy_episode(
            env, policy, state, time_step, (), reset_key, reset_key, profiles,
            deterministic=True, record_step=record, environment_step_keys=step_keys,
        )
        records["active"] = active
        records["cost"] = jnp.where(active, records["cost"], 0.)
        return jnp.sum(records["cost"]).astype(jnp.float32), records

    return rollout
