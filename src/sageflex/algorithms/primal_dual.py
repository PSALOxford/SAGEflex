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

    regime: str
    fixed_penalties: jax.Array
    dual_learning_rates: jax.Array
    num_updates: int
    dual_update_every: int


def resolve_constraint_schedule(
    config: Any,
    constraint_names: tuple[str, ...],
) -> ConstraintSchedule:
    """Validate soft penalties or hard dual learning in constraint order."""
    if config.constraint_regime == "soft":
        if type(config.num_primal_steps) is not int or config.num_primal_steps <= 0:
            raise ValueError("num_primal_steps must be a positive integer.")
        fixed = align_constraint_weights(
            config.constraint_coeffs,
            constraint_names,
            field_name="constraint_coeffs",
        )
        return ConstraintSchedule(
            regime="soft",
            fixed_penalties=jnp.asarray(fixed, dtype=jnp.float32),
            dual_learning_rates=jnp.zeros((len(constraint_names),), dtype=jnp.float32),
            num_updates=config.num_primal_steps,
            dual_update_every=1,
        )

    if config.constraint_regime == "hard":
        if (
            type(config.num_dual_iterations) is not int
            or config.num_dual_iterations <= 0
        ):
            raise ValueError("num_dual_iterations must be a positive integer.")
        if (
            type(config.primal_steps_per_dual) is not int
            or config.primal_steps_per_dual <= 0
        ):
            raise ValueError("primal_steps_per_dual must be a positive integer.")
        learning_rates = align_constraint_weights(
            config.constraint_lrs,
            constraint_names,
            field_name="constraint_lrs",
        )
        return ConstraintSchedule(
            regime="hard",
            fixed_penalties=jnp.zeros((len(constraint_names),), dtype=jnp.float32),
            dual_learning_rates=jnp.asarray(learning_rates, dtype=jnp.float32),
            num_updates=config.num_dual_iterations * config.primal_steps_per_dual,
            dual_update_every=config.primal_steps_per_dual,
        )

    raise ValueError("constraint_regime must be exactly 'soft' or 'hard'.")


def reward_penalties(
    schedule: ConstraintSchedule,
    multipliers: jax.Array,
) -> jax.Array:
    """Return the coefficients used by one policy rollout."""
    if schedule.regime == "soft":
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
    if schedule.regime == "soft":
        return multipliers

    completes_dual_cycle = update_count % schedule.dual_update_every == 0
    return jax.lax.cond(
        completes_dual_cycle,
        lambda current: jnp.maximum(
            jnp.float32(0.0),
            current + schedule.dual_learning_rates * mean_violations,
        ),
        lambda current: current,
        multipliers,
    )
