"""Constraint optimisation shared by policy algorithms.

This module contains only the fixed-penalty choice and the projected dual
ascent equation. IPPO and MAPPO keep their own reward, rollout, and PPO maths.
"""

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp

from sageflex.algorithms.api import align_constraint_weights


@dataclass(frozen=True, slots=True)
class ConstraintSchedule:
    """Static experiment choice resolved before the learner is JIT compiled."""

    mode: str
    fixed_penalties: jax.Array
    dual_learning_rates: jax.Array
    total_updates: int
    dual_update_interval: int


def resolve_constraint_schedule(
    config: Any,
    constraint_names: tuple[str, ...],
) -> ConstraintSchedule:
    """Validate soft penalties or hard dual learning in constraint order."""
    if config.constraint_mode == "soft":
        if type(config.training_updates) is not int or config.training_updates <= 0:
            raise ValueError("training_updates must be a positive integer.")
        fixed = align_constraint_weights(
            config.constraint_penalties,
            constraint_names,
            field_name="constraint_penalties",
        )
        return ConstraintSchedule(
            mode="soft",
            fixed_penalties=jnp.asarray(fixed, dtype=jnp.float32),
            dual_learning_rates=jnp.zeros((len(constraint_names),), dtype=jnp.float32),
            total_updates=config.training_updates,
            dual_update_interval=1,
        )

    if config.constraint_mode == "hard":
        if (
            type(config.dual_updates) is not int
            or config.dual_updates <= 0
        ):
            raise ValueError("dual_updates must be a positive integer.")
        if (
            type(config.policy_updates_per_dual_update) is not int
            or config.policy_updates_per_dual_update <= 0
        ):
            raise ValueError("policy_updates_per_dual_update must be a positive integer.")
        learning_rates = align_constraint_weights(
            config.dual_learning_rates,
            constraint_names,
            field_name="dual_learning_rates",
        )
        return ConstraintSchedule(
            mode="hard",
            fixed_penalties=jnp.zeros((len(constraint_names),), dtype=jnp.float32),
            dual_learning_rates=jnp.asarray(learning_rates, dtype=jnp.float32),
            total_updates=config.dual_updates * config.policy_updates_per_dual_update,
            dual_update_interval=config.policy_updates_per_dual_update,
        )

    raise ValueError("constraint_mode must be exactly 'soft' or 'hard'.")


def reward_penalties(
    schedule: ConstraintSchedule,
    multipliers: jax.Array,
) -> jax.Array:
    """Return the coefficients used by one policy rollout."""
    if schedule.mode == "soft":
        return schedule.fixed_penalties
    return multipliers


def update_multipliers(
    schedule: ConstraintSchedule,
    multipliers: jax.Array,
    mean_violations: jax.Array,
    update_count: jax.Array,
) -> jax.Array:
    """Apply scheduled projected ascent for hard constraints.

    The scientific update is
    ``lambda = max(0, lambda + learning_rate * mean_violation)``.
    """
    if schedule.mode == "soft":
        return multipliers

    completes_dual_cycle = update_count % schedule.dual_update_interval == 0
    return jax.lax.cond(
        completes_dual_cycle,
        lambda current: jnp.maximum(
            jnp.float32(0.0),
            current + schedule.dual_learning_rates * mean_violations,
        ),
        lambda current: current,
        multipliers,
    )
