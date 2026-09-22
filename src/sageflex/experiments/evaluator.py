"""Policy-native evaluation with explicit episode-state semantics."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from itertools import islice
import time
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from sageflex.algorithms.api import (
    PolicyEpisodeContext,
    Policy,
    align_constraint_weights,
)
from sageflex.algorithms.tools.rollout import (
    episode_next_time_indices,
    slice_episode_step,
)
from sageflex.data.scenario import EpisodeBatchWithMetadata, EpisodeMetadata
from sageflex.envs.tools.interface import SAGEflexEnv


EvaluationMode = Literal["independent", "chronological_carry"]
ConstraintMode = Literal["soft", "hard"]
EpisodeBatchSource = Sequence[EpisodeBatchWithMetadata] | Callable[
    [], Iterable[EpisodeBatchWithMetadata]
]


@dataclass(frozen=True, slots=True)
class EpisodeConstraintKPI:
    """Raw-unit events and the dimensionless learning magnitude in one episode."""

    violation_events: int
    applicable_events: int
    frequency: float
    cumulative_magnitude: float
    normalized_cumulative_magnitude: float


@dataclass(frozen=True, slots=True)
class AggregateConstraintKPI:
    """Constraint events pooled across episodes and evaluation seeds."""

    violation_events: int
    applicable_events: int
    frequency: float
    mean_episode_magnitude: float
    mean_episode_normalized_magnitude: float


@dataclass(frozen=True, slots=True)
class SolverKPI:
    """Solver failures and residuals over active environment transitions."""

    observation_count: int
    failure_count: int
    failure_frequency: float
    finite_residual_count: int
    nonfinite_residual_count: int
    residual_mean: float | None
    residual_max: float | None


@dataclass(frozen=True, slots=True)
class EpisodeEvaluation:
    """Numeric result and source identity for one policy episode."""

    evaluation_seed: int
    episode_index: int
    source_block_id: int
    timeline_start: int
    timeline_end: int
    manifest_step: int
    step_count: int
    episode_return: float | None
    economic_cost: float
    normalized_constraint_violation: float
    terminated: bool
    truncated: bool
    agent_constraints: Mapping[str, EpisodeConstraintKPI]
    global_constraints: Mapping[str, EpisodeConstraintKPI]
    solvers: Mapping[str, SolverKPI]


@dataclass(frozen=True, slots=True)
class AggregateEvaluation:
    """Pooled scalar summaries for a seed or complete evaluation."""

    episode_count: int
    step_count: int
    episode_return_mean: float | None
    economic_cost_total: float
    economic_cost_mean: float
    economic_cost_median: float
    economic_cost_std: float
    normalized_constraint_violation_mean: float
    terminated_count: int
    truncated_count: int
    agent_constraints: Mapping[str, AggregateConstraintKPI]
    global_constraints: Mapping[str, AggregateConstraintKPI]
    solvers: Mapping[str, SolverKPI]


@dataclass(frozen=True, slots=True)
class SeedEvaluation:
    """Raw episode results and their aggregate for one independent seed."""

    seed: int
    episodes: tuple[EpisodeEvaluation, ...]
    aggregate: AggregateEvaluation
    wall_time_seconds: float


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """Complete multi-seed report returned by :func:`evaluate_policy`."""

    mode: EvaluationMode
    constraint_mode: ConstraintMode
    deterministic: bool
    information_set: str
    kpi_denominator_policy: str
    evaluation_seeds: tuple[int, ...]
    per_seed: tuple[SeedEvaluation, ...]
    aggregate: AggregateEvaluation
    wall_time_seconds: float


@dataclass(frozen=True, slots=True)
class _EpisodeInput:
    profiles: dict[str, dict[str, jax.Array]]
    metadata: EpisodeMetadata


@struct.dataclass
class _RolloutStep:
    """Small device-side evaluation record emitted for each transition."""

    economic_cost: jax.Array  # float32 scalar
    return_component: jax.Array  # float32 scalar
    normalized_constraint_violation: jax.Array  # float32 scalar
    agent_normalized_magnitudes: dict[str, jax.Array]  # float32 scalars, agent-averaged
    global_normalized_magnitudes: dict[str, jax.Array]  # float32 scalars
    terminated: jax.Array  # bool scalar
    truncated: jax.Array  # bool scalar
    raw_agent_violations: dict[str, jax.Array]  # each float32 (A,)
    raw_global_violations: dict[str, jax.Array]  # each float32 scalar
    agent_applicability: dict[str, jax.Array]  # each bool (A,)
    global_applicability: dict[str, jax.Array]  # each bool scalar
    solver_telemetry: dict[str, jax.Array]  # scalar convergence/residual leaves


def _event_frequency(violations: int, applicable: int) -> float:
    if applicable == 0:
        return 0.0
    return float(violations / applicable)


def _validate_seeds(evaluation_seeds: Sequence[int]) -> tuple[int, ...]:
    seeds = tuple(evaluation_seeds)
    if not seeds:
        raise ValueError("evaluation_seeds must contain at least one seed.")
    maximum_seed = int(np.iinfo(np.uint32).max)
    if any(type(seed) is not int or not 0 <= seed <= maximum_seed for seed in seeds):
        raise ValueError(
            "evaluation_seeds must contain Python ints in the uint32 range."
        )
    if len(set(seeds)) != len(seeds):
        raise ValueError("evaluation_seeds must be unique.")
    return seeds


def _iter_episodes(
    episode_batches: Iterable[EpisodeBatchWithMetadata],
    episode_length: int,
) -> Iterator[_EpisodeInput]:
    for batch_index, batch in enumerate(episode_batches):
        if not isinstance(batch, EpisodeBatchWithMetadata):
            raise TypeError(
                f"episode_batches[{batch_index}] must be an "
                "EpisodeBatchWithMetadata."
            )
        leaves = jax.tree.leaves(batch.profiles)
        if not leaves:
            raise ValueError(
                f"episode_batches[{batch_index}].profiles must be non-empty."
            )
        batch_size = len(batch.metadata)
        if batch_size == 0:
            raise ValueError(
                f"episode_batches[{batch_index}].metadata must be non-empty."
            )
        for leaf in leaves:
            if leaf.ndim != 3:
                raise ValueError(
                    "Every EpisodeBatchWithMetadata profile leaf must have shape "
                    "(B, P_group, T)."
                )
            if leaf.shape[0] != batch_size or leaf.shape[-1] != episode_length:
                raise ValueError(
                    "EpisodeBatchWithMetadata profile shapes must match metadata length "
                    f"B={batch_size} and environment horizon T={episode_length}."
                )
            if np.dtype(leaf.dtype) != np.dtype(np.float32):
                raise ValueError(
                    "Every EpisodeBatchWithMetadata profile leaf must be float32."
                )

        for row, metadata in enumerate(batch.metadata):
            _validate_metadata(metadata, episode_length)
            profiles = jax.tree.map(lambda values: values[row], batch.profiles)
            yield _EpisodeInput(profiles=profiles, metadata=metadata)


def _validate_metadata(metadata: EpisodeMetadata, episode_length: int) -> None:
    if not isinstance(metadata, EpisodeMetadata):
        raise TypeError(
            "EpisodeBatchWithMetadata.metadata entries must be EpisodeMetadata."
        )
    values = (
        metadata.source_block_id,
        metadata.timeline_start,
        metadata.timeline_end,
        metadata.manifest_step,
    )
    if any(type(value) is not int for value in values):
        raise TypeError("EpisodeMetadata fields must be Python ints.")
    if metadata.source_block_id < 0:
        raise ValueError("EpisodeMetadata.source_block_id must be non-negative.")
    if metadata.source_block_id > np.iinfo(np.int32).max:
        raise ValueError("EpisodeMetadata.source_block_id must fit in int32.")
    if metadata.manifest_step <= 0:
        raise ValueError("EpisodeMetadata.manifest_step must be positive.")
    expected_end = (
        metadata.timeline_start + (episode_length - 1) * metadata.manifest_step
    )
    if metadata.timeline_end != expected_end:
        raise ValueError(
            "EpisodeMetadata timeline bounds do not match the environment "
            "horizon and manifest_step."
        )


def _validate_chronology(
    previous: EpisodeMetadata,
    current: EpisodeMetadata,
) -> None:
    if current.independent_segment_id != previous.independent_segment_id:
        raise ValueError(
            "chronological_carry cannot cross independent source segments. "
            "Use mode='independent', select a window within one segment, "
            "or provide continuous profile data."
        )
    if current.manifest_step != previous.manifest_step:
        raise ValueError("chronological_carry requires one unchanged manifest_step.")
    if current.source_block_id != previous.source_block_id + 1:
        raise ValueError(
            "chronological_carry rejects source-block gaps and wraparound."
        )
    expected_start = previous.timeline_end + previous.manifest_step
    if current.timeline_start != expected_start:
        raise ValueError(
            "chronological_carry requires next.timeline_start == "
            "previous.timeline_end + manifest_step; timeline gap or "
            "wraparound detected."
        )


@contextmanager
def _open_episode_batches(
    source: EpisodeBatchSource,
) -> Iterator[Iterator[EpisodeBatchWithMetadata]]:
    """Own one reader per seed, including when evaluation raises or is cancelled."""
    if callable(source):
        batches = source()
        try:
            batch_iterator = iter(batches)
        except TypeError as error:
            raise TypeError(
                "episode_batches factory must return an iterable."
            ) from error
    else:
        if not isinstance(source, Sequence):
            raise TypeError(
                "episode_batches must be a re-iterable Sequence or a factory."
            )
        batch_iterator = iter(source)
    try:
        yield batch_iterator
    finally:
        close = getattr(batch_iterator, "close", None)
        if close is not None:
            close()


def _constraint_name_maps(
    env: SAGEflexEnv,
) -> tuple[dict[str, str], dict[str, str]]:
    agent_map = {
        constraint.name: constraint.raw_name
        for constraint in env.agent_constraint_specs
    }
    if set(agent_map) != set(env.agent_constraint_names):
        raise ValueError(
            "env.agent_constraint_specs must map every public agent constraint "
            "name to one raw physical-unit name."
        )
    global_map = dict(env.global_constraint_raw_names)
    if set(global_map) != set(env.global_constraint_names):
        raise ValueError(
            "env.global_constraint_raw_names must map every public global "
            "constraint name to one raw physical-unit name."
        )
    return agent_map, global_map


def _select_active(active: jax.Array, candidate: Any, previous: Any) -> Any:
    return jax.tree.map(
        lambda new, old: jnp.where(active, new, old),
        candidate,
        previous,
    )


@lru_cache(maxsize=16)
def _build_rollout(
    env: SAGEflexEnv,
    deterministic: bool,
    constraint_mode: ConstraintMode,
    agent_constraint_penalties: tuple[float, ...],
    global_constraint_penalties: tuple[float, ...],
):
    """Compile one episode scan while keeping host metadata outside JAX.

    Equivalent Python control flow is: act, step, and record while the episode
    is active; after termination, preserve every carry and mark fixed-horizon
    scan rows invalid. This retains one static ``T``-step JAX program without
    allowing filler rows to change policy, physical, or RNG state.
    """

    agent_penalties = jnp.asarray(
        agent_constraint_penalties, dtype=jnp.float32
    )
    global_penalties = jnp.asarray(
        global_constraint_penalties, dtype=jnp.float32
    )

    @jax.jit
    def rollout(
        policy: Policy,
        state: Any,
        time_step: Any,
        policy_state: Any,
        action_key: jax.Array,
        environment_key: jax.Array,
        profiles: dict[str, dict[str, jax.Array]],
    ) -> tuple[
        Any,
        Any,
        jax.Array,
        jax.Array,
        jax.Array,
        _RolloutStep,
    ]:
        next_indices = episode_next_time_indices(
            num_steps=env.episode_length,
            episode_length=env.episode_length,
        )  # int32 (T,)

        def step(carry, next_time_index):
            (
                current_state,
                current_time_step,
                current_policy_state,
                current_action_key,
                current_environment_key,
                active,
            ) = carry

            candidate_action_key, policy_key = jax.random.split(current_action_key)
            policy_time_step = current_time_step.replace(
                observations=jax.tree.map(
                    lambda values: jnp.where(active, values, jnp.zeros_like(values)),
                    current_time_step.observations,
                ),
                global_observation=jnp.where(
                    active,
                    current_time_step.global_observation,
                    jnp.zeros_like(current_time_step.global_observation),
                ),
            )
            actions, candidate_policy_state, _ = policy.act(
                current_policy_state,
                policy_time_step,
                policy_key,
                deterministic=deterministic,
            )
            actions = jax.tree.map(
                lambda values: jnp.where(active, values, jnp.zeros_like(values)),
                actions,
            )

            candidate_environment_key, step_key = jax.random.split(
                current_environment_key
            )
            next_profile_step = slice_episode_step(profiles, next_time_index)
            candidate_state, candidate_time_step, telemetry = env.step_with_telemetry(
                step_key,
                current_state,
                actions,
                next_profile_step,
            )
            next_state = _select_active(active, candidate_state, current_state)
            next_time_step = _select_active(
                active, candidate_time_step, current_time_step
            )
            next_policy_state = _select_active(
                active, candidate_policy_state, current_policy_state
            )
            next_action_key = jnp.where(
                active, candidate_action_key, current_action_key
            )
            next_environment_key = jnp.where(
                active, candidate_environment_key, current_environment_key
            )
            done = jnp.logical_or(
                candidate_time_step.terminated,
                candidate_time_step.truncated,
            )
            next_active = jnp.logical_and(active, jnp.logical_not(done))
            economic_cost = (
                jnp.sum(candidate_time_step.costs.raw_agent)
                + candidate_time_step.costs.raw_global_extra
            ).astype(jnp.float32)
            base_rewards = jnp.stack(
                [candidate_time_step.rewards[name] for name in env.agents]
            )
            constraint_penalty = jnp.zeros_like(base_rewards)
            normalized_constraint_violation = jnp.asarray(0.0, dtype=jnp.float32)
            agent_normalized_magnitudes = {}
            global_normalized_magnitudes = {}
            for index, name in enumerate(env.agent_constraint_names):
                values = jnp.where(
                    candidate_time_step.constraints.agent_applicability[name],
                    candidate_time_step.constraints.normalised_agent_violations[name],
                    0.0,
                )
                constraint_penalty = (
                    constraint_penalty + values * agent_penalties[index]
                )
                magnitude = jnp.sum(values) / env.agent_constraint_denoms[name]
                agent_normalized_magnitudes[name] = magnitude
                normalized_constraint_violation = normalized_constraint_violation + magnitude
            global_penalty = jnp.asarray(0.0, dtype=jnp.float32)
            for index, name in enumerate(env.global_constraint_names):
                value = jnp.where(
                    candidate_time_step.constraints.global_applicability[name],
                    candidate_time_step.constraints.normalised_global_violations[name],
                    0.0,
                )
                global_penalty = global_penalty + value * global_penalties[index]
                global_normalized_magnitudes[name] = value
                normalized_constraint_violation = (
                    normalized_constraint_violation + value
                )
            if constraint_mode == "soft":
                base_rewards = base_rewards - (
                    constraint_penalty + global_penalty
                ) / 1000.0
            return_component = jnp.mean(base_rewards).astype(jnp.float32)
            solver_telemetry = {
                name: value
                for name, value in telemetry.items()
                if name.endswith("_solver_converged")
                or name.endswith("_solver_residual")
            }
            record = _RolloutStep(
                economic_cost=economic_cost,
                return_component=return_component,
                normalized_constraint_violation=normalized_constraint_violation,
                agent_normalized_magnitudes=agent_normalized_magnitudes,
                global_normalized_magnitudes=global_normalized_magnitudes,
                terminated=candidate_time_step.terminated,
                truncated=candidate_time_step.truncated,
                raw_agent_violations=(
                    candidate_time_step.constraints.raw_agent_violations
                ),
                raw_global_violations=(
                    candidate_time_step.constraints.raw_global_violations
                ),
                agent_applicability=(
                    candidate_time_step.constraints.agent_applicability
                ),
                global_applicability=(
                    candidate_time_step.constraints.global_applicability
                ),
                solver_telemetry=solver_telemetry,
            )
            next_carry = (
                next_state,
                next_time_step,
                next_policy_state,
                next_action_key,
                next_environment_key,
                next_active,
            )
            return next_carry, (active, record)

        initial_carry = (
            state,
            time_step,
            policy_state,
            action_key,
            environment_key,
            jnp.asarray(True, dtype=jnp.bool_),
        )
        final_carry, (valid, records) = jax.lax.scan(
            step,
            initial_carry,
            next_indices,
        )
        final_state, _, final_policy_state, action_key, environment_key, _ = final_carry
        return (
            final_state,
            final_policy_state,
            action_key,
            environment_key,
            valid,
            records,
        )

    return rollout


def _constraint_episode_kpis(
    raw_values: Mapping[str, np.ndarray],
    normalized_magnitudes: Mapping[str, np.ndarray],
    applicability: Mapping[str, np.ndarray],
    valid: np.ndarray,
    name_map: Mapping[str, str],
    *,
    violation_eps: float,
) -> dict[str, EpisodeConstraintKPI]:
    results: dict[str, EpisodeConstraintKPI] = {}
    for name, raw_name in name_map.items():
        values = np.asarray(raw_values[raw_name])
        applies = np.asarray(applicability[name], dtype=np.bool_)
        active_shape = (valid.shape[0],) + (1,) * (applies.ndim - 1)
        applies = np.logical_and(applies, valid.reshape(active_shape))
        selected = values[applies]
        if selected.size and (
            not np.all(np.isfinite(selected)) or np.any(selected < 0.0)
        ):
            raise ValueError(
                f"Applicable raw constraint {raw_name!r} must be finite and "
                "non-negative."
            )
        violation_events = int(np.count_nonzero(selected > violation_eps))
        applicable_events = int(selected.size)
        results[name] = EpisodeConstraintKPI(
            violation_events=violation_events,
            applicable_events=applicable_events,
            frequency=_event_frequency(violation_events, applicable_events),
            cumulative_magnitude=float(np.sum(selected, dtype=np.float64)),
            normalized_cumulative_magnitude=float(
                np.sum(np.asarray(normalized_magnitudes[name])[valid], dtype=np.float64)
            ),
        )
    return results


def _solver_episode_kpis(
    telemetry: Mapping[str, np.ndarray],
    valid: np.ndarray,
) -> dict[str, SolverKPI]:
    converged_suffix = "_solver_converged"
    solver_names = tuple(
        name[: -len(converged_suffix)]
        for name in telemetry
        if name.endswith(converged_suffix)
    )
    results: dict[str, SolverKPI] = {}
    for solver_name in solver_names:
        converged_name = f"{solver_name}{converged_suffix}"
        residual_name = f"{solver_name}_solver_residual"
        if residual_name not in telemetry:
            raise ValueError(
                f"Solver telemetry {converged_name!r} requires " f"{residual_name!r}."
            )
        converged = np.asarray(telemetry[converged_name])
        residual = np.asarray(telemetry[residual_name])
        if converged.shape != valid.shape or residual.shape != valid.shape:
            raise ValueError(
                "Solver convergence and residual telemetry must be scalar."
            )
        selected_converged = converged[valid].astype(np.bool_)
        selected_residual = residual[valid].astype(np.float64)
        finite = np.isfinite(selected_residual)
        finite_residuals = selected_residual[finite]
        observation_count = int(selected_converged.size)
        failure_count = int(np.count_nonzero(~selected_converged))
        results[solver_name] = SolverKPI(
            observation_count=observation_count,
            failure_count=failure_count,
            failure_frequency=_event_frequency(failure_count, observation_count),
            finite_residual_count=int(finite_residuals.size),
            nonfinite_residual_count=int(np.count_nonzero(~finite)),
            residual_mean=(
                float(np.mean(finite_residuals)) if finite_residuals.size else None
            ),
            residual_max=(
                float(np.max(finite_residuals)) if finite_residuals.size else None
            ),
        )
    return results


def _build_episode_evaluation(
    *,
    evaluation_seed: int,
    episode_index: int,
    metadata: EpisodeMetadata,
    valid: np.ndarray,
    records: _RolloutStep,
    agent_name_map: Mapping[str, str],
    global_name_map: Mapping[str, str],
    violation_eps: float,
    constraint_mode: ConstraintMode,
) -> EpisodeEvaluation:
    valid_steps = int(np.count_nonzero(valid))
    if valid_steps == 0:
        raise ValueError("An evaluation episode must execute at least one step.")
    final_index = valid_steps - 1
    terminated = bool(np.asarray(records.terminated)[final_index])
    truncated = bool(np.asarray(records.truncated)[final_index])
    if not (terminated or truncated):
        raise ValueError(
            "The environment must terminate or truncate by the profile horizon."
        )
    telemetry = {
        name: np.asarray(value) for name, value in records.solver_telemetry.items()
    }
    return EpisodeEvaluation(
        evaluation_seed=evaluation_seed,
        episode_index=episode_index,
        source_block_id=metadata.source_block_id,
        timeline_start=metadata.timeline_start,
        timeline_end=metadata.timeline_end,
        manifest_step=metadata.manifest_step,
        step_count=valid_steps,
        episode_return=(
            float(
                np.sum(
                    np.asarray(records.return_component)[valid],
                    dtype=np.float64,
                )
            )
            if constraint_mode == "soft"
            else None
        ),
        economic_cost=float(
            np.sum(np.asarray(records.economic_cost)[valid], dtype=np.float64)
        ),
        normalized_constraint_violation=float(
            np.sum(
                np.asarray(records.normalized_constraint_violation)[valid],
                dtype=np.float64,
            )
        ),
        terminated=terminated,
        truncated=truncated,
        agent_constraints=_constraint_episode_kpis(
            records.raw_agent_violations,
            records.agent_normalized_magnitudes,
            records.agent_applicability,
            valid,
            agent_name_map,
            violation_eps=violation_eps,
        ),
        global_constraints=_constraint_episode_kpis(
            records.raw_global_violations,
            records.global_normalized_magnitudes,
            records.global_applicability,
            valid,
            global_name_map,
            violation_eps=violation_eps,
        ),
        solvers=_solver_episode_kpis(telemetry, valid),
    )


def _aggregate_constraints(
    constraints: Sequence[Mapping[str, EpisodeConstraintKPI]],
) -> dict[str, AggregateConstraintKPI]:
    results: dict[str, AggregateConstraintKPI] = {}
    for name in constraints[0]:
        values = [episode_constraints[name] for episode_constraints in constraints]
        violations = sum(value.violation_events for value in values)
        applicable = sum(value.applicable_events for value in values)
        applicable_magnitudes = [
            value.cumulative_magnitude
            for value in values
            if value.applicable_events > 0
        ]
        results[name] = AggregateConstraintKPI(
            violation_events=violations,
            applicable_events=applicable,
            frequency=_event_frequency(violations, applicable),
            mean_episode_magnitude=(
                float(np.mean(applicable_magnitudes)) if applicable_magnitudes else 0.0
            ),
            mean_episode_normalized_magnitude=float(np.mean([
                value.normalized_cumulative_magnitude for value in values
            ])),
        )
    return results


def _aggregate_solvers(
    episodes: Sequence[EpisodeEvaluation],
) -> dict[str, SolverKPI]:
    solver_names = tuple(episodes[0].solvers)
    if any(tuple(episode.solvers) != solver_names for episode in episodes):
        raise ValueError("Solver telemetry names changed between episodes.")
    results: dict[str, SolverKPI] = {}
    for name in solver_names:
        values = [episode.solvers[name] for episode in episodes]
        observations = sum(value.observation_count for value in values)
        failures = sum(value.failure_count for value in values)
        finite_count = sum(value.finite_residual_count for value in values)
        nonfinite_count = sum(value.nonfinite_residual_count for value in values)
        residual_sum = sum(
            (value.residual_mean or 0.0) * value.finite_residual_count
            for value in values
        )
        residual_maxima = [
            value.residual_max for value in values if value.residual_max is not None
        ]
        results[name] = SolverKPI(
            observation_count=observations,
            failure_count=failures,
            failure_frequency=_event_frequency(failures, observations),
            finite_residual_count=finite_count,
            nonfinite_residual_count=nonfinite_count,
            residual_mean=(residual_sum / finite_count if finite_count else None),
            residual_max=(max(residual_maxima) if residual_maxima else None),
        )
    return results


def _aggregate_episodes(
    episodes: Sequence[EpisodeEvaluation],
) -> AggregateEvaluation:
    if not episodes:
        raise ValueError("Cannot aggregate an empty episode sequence.")
    costs = np.asarray(
        [episode.economic_cost for episode in episodes], dtype=np.float64
    )
    episode_returns = [episode.episode_return for episode in episodes]
    if any(value is None for value in episode_returns) and not all(
        value is None for value in episode_returns
    ):
        raise ValueError("Episode return availability changed between episodes.")
    normalized_violations = np.asarray(
        [episode.normalized_constraint_violation for episode in episodes],
        dtype=np.float64,
    )
    return AggregateEvaluation(
        episode_count=len(episodes),
        step_count=sum(episode.step_count for episode in episodes),
        episode_return_mean=(
            None
            if episode_returns[0] is None
            else float(np.mean(np.asarray(episode_returns, dtype=np.float64)))
        ),
        economic_cost_total=float(np.sum(costs)),
        economic_cost_mean=float(np.mean(costs)),
        economic_cost_median=float(np.median(costs)),
        economic_cost_std=float(np.std(costs)),
        normalized_constraint_violation_mean=float(
            np.mean(normalized_violations)
        ),
        terminated_count=sum(episode.terminated for episode in episodes),
        truncated_count=sum(episode.truncated for episode in episodes),
        agent_constraints=_aggregate_constraints(
            [episode.agent_constraints for episode in episodes]
        ),
        global_constraints=_aggregate_constraints(
            [episode.global_constraints for episode in episodes]
        ),
        solvers=_aggregate_solvers(episodes),
    )


def _initial_physical_state(env: SAGEflexEnv, state: Any) -> tuple[jax.Array, ...]:
    return tuple(getattr(state, field) for field in env.physical_state_fields)


@lru_cache(maxsize=16)
def _build_independent_batch_rollout(env: SAGEflexEnv, rollout):
    """Amortize host dispatch without changing the serial episode RNG stream."""
    @jax.jit
    def rollout_batch(policy, policy_state, action_key, environment_key,
                      profiles, contexts):
        def episode_step(carry, episode_input):
            current_policy_state, current_action_key, current_environment_key = carry
            episode_profiles, context = episode_input
            current_policy_state = policy.prepare_episode(current_policy_state, context)
            current_policy_state = policy.reset(current_policy_state, jnp.asarray(True))
            current_environment_key, reset_key = jax.random.split(current_environment_key)
            initial_step = slice_episode_step(episode_profiles, 0)
            state, time_step = env.reset(reset_key, initial_step)
            _, next_policy_state, next_action_key, next_environment_key, valid, records = rollout(
                policy, state, time_step, current_policy_state,
                current_action_key, current_environment_key, episode_profiles,
            )
            return (next_policy_state, next_action_key, next_environment_key), (valid, records)

        return jax.lax.scan(
            episode_step, (policy_state, action_key, environment_key), (profiles, contexts)
        )

    return rollout_batch


def evaluate_policy(
    env: SAGEflexEnv,
    policy: Policy,
    episode_batches: EpisodeBatchSource,
    *,
    evaluation_seeds: Sequence[int],
    mode: EvaluationMode = "independent",
    deterministic: bool = True,
    information_set: str = "current_observation",
    initial_state_arrays: tuple[jax.Array, ...] | None = None,
    violation_eps: float = 1e-8,
    constraint_mode: ConstraintMode = "soft",
    constraint_penalties: Mapping[str, float] | None = None,
    batch_size: int = 1,
) -> EvaluationResult:
    """Evaluate a Policy over fixed scenarios and independent RNG seeds.

    ``independent`` resets physical state for every episode. The separately
    named ``chronological_carry`` mode carries only declared physical state and
    first checks that metadata describes adjacent source blocks and timestamps
    within the same continuous source segment.
    Policy state follows the Policy protocol in both modes: it is prepared and
    reset at every episode boundary, then carried through every active step.
    ``batch_size`` groups independent episodes into one compiled call, with
    sequential RNG/policy-state progression and an exact-size final batch.
    It does not parallelize episodes. Chronological carry and explicit initial
    physical states keep their host-validated, single-episode reset boundary.
    Each seed opens one data iterator and closes it, when supported, on success,
    failure or cancellation. A caller-owned episode provider remains open.
    """
    if mode not in ("independent", "chronological_carry"):
        raise ValueError("mode must be exactly 'independent' or 'chronological_carry'.")
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")
    if constraint_mode not in ("soft", "hard"):
        raise ValueError("constraint_mode must be exactly 'soft' or 'hard'.")
    if type(deterministic) is not bool:
        raise TypeError("deterministic must be a Python bool.")
    if information_set != "current_observation":
        raise ValueError(
            "The current evaluator certifies only information_set="
            "'current_observation'."
        )
    if not np.isfinite(violation_eps) or violation_eps < 0.0:
        raise ValueError("violation_eps must be finite and non-negative.")
    if type(env.episode_length) is not int or env.episode_length <= 0:
        raise ValueError("env.episode_length must be a positive Python int.")

    seeds = _validate_seeds(evaluation_seeds)
    agent_name_map, global_name_map = _constraint_name_maps(env)
    coefficients = {} if constraint_penalties is None else constraint_penalties
    if constraint_mode == "hard" and coefficients:
        raise ValueError("Hard evaluation does not use constraint_penalties.")
    constraint_names = (
        *env.agent_constraint_names,
        *env.global_constraint_names,
    )
    aligned_coefficients = align_constraint_weights(
        coefficients,
        constraint_names,
        field_name="constraint_penalties",
    )
    agent_constraint_count = len(env.agent_constraint_names)
    agent_penalties = aligned_coefficients[:agent_constraint_count]
    global_penalties = aligned_coefficients[agent_constraint_count:]
    rollout = _build_rollout(
        env,
        deterministic,
        constraint_mode,
        agent_penalties,
        global_penalties,
    )
    rollout_batch = _build_independent_batch_rollout(env, rollout)

    start_time = time.perf_counter()
    seed_evaluations: list[SeedEvaluation] = []
    all_episode_evaluations: list[EpisodeEvaluation] = []
    reference_metadata: list[EpisodeMetadata] = []
    for seed in seeds:
        seed_start_time = time.perf_counter()
        base_key = jax.random.PRNGKey(seed)
        environment_key = jax.random.fold_in(base_key, 0)
        action_key = jax.random.fold_in(base_key, 1)
        policy_state = policy.initial_state(())
        previous_state: Any | None = None
        previous_metadata: EpisodeMetadata | None = None
        current_seed_evaluations: list[EpisodeEvaluation] = []

        with _open_episode_batches(episode_batches) as batch_stream:
            episode_stream = enumerate(_iter_episodes(batch_stream, env.episode_length))
            episodes_per_call = (
                batch_size if mode == "independent" and initial_state_arrays is None else 1
            )
            while episodes := tuple(islice(episode_stream, episodes_per_call)):
                for episode_index, episode in episodes:
                    metadata = episode.metadata
                    if previous_metadata is not None and mode == "chronological_carry":
                        previous_episode = current_seed_evaluations[-1]
                        if previous_episode.step_count != env.episode_length:
                            raise ValueError(
                                "chronological_carry cannot continue after episode "
                                f"{previous_episode.episode_index} ended early "
                                f"({previous_episode.step_count}/{env.episode_length} "
                                "steps). Carrying its state would skip unsimulated "
                                "time. Use independent evaluation or resolve the "
                                "early termination before carrying state."
                            )
                        _validate_chronology(previous_metadata, metadata)
                    previous_metadata = metadata
                    if seed == seeds[0]:
                        reference_metadata.append(metadata)
                    elif (
                        episode_index >= len(reference_metadata)
                        or metadata != reference_metadata[episode_index]
                    ):
                        raise ValueError(
                            "episode_batches must yield the same episode metadata "
                            "for every evaluation seed."
                        )

                if episodes_per_call > 1:
                    profiles = jax.tree.map(
                        lambda *rows: jnp.stack(rows),
                        *(episode.profiles for _, episode in episodes),
                    )
                    contexts = PolicyEpisodeContext(
                        episode_index=jnp.asarray([index for index, _ in episodes], dtype=jnp.int32),
                        source_block_id=jnp.asarray(
                            [episode.metadata.source_block_id for _, episode in episodes],
                            dtype=jnp.int32,
                        ),
                    )
                    (policy_state, action_key, environment_key), (valid, records) = rollout_batch(
                        policy, policy_state, action_key, environment_key,
                        profiles, contexts,
                    )
                else:
                    episode_index, episode = episodes[0]
                    context = PolicyEpisodeContext(
                        episode_index=jnp.asarray(episode_index, dtype=jnp.int32),
                        source_block_id=jnp.asarray(episode.metadata.source_block_id, dtype=jnp.int32),
                    )
                    policy_state = policy.prepare_episode(policy_state, context)
                    policy_state = policy.reset(policy_state, jnp.asarray(True, dtype=jnp.bool_))
                    environment_key, reset_key = jax.random.split(environment_key)
                    initial_step = slice_episode_step(episode.profiles, 0)
                    if mode == "chronological_carry" and previous_state is not None:
                        physical_state = _initial_physical_state(env, previous_state)
                        state, time_step = env.reset_from_state(reset_key, initial_step, physical_state)
                    elif initial_state_arrays is not None:
                        state, time_step = env.reset_from_state(reset_key, initial_step, initial_state_arrays)
                    else:
                        state, time_step = env.reset(reset_key, initial_step)
                    previous_state, policy_state, action_key, environment_key, valid, records = rollout(
                        policy, state, time_step, policy_state,
                        action_key, environment_key, episode.profiles,
                    )
                    valid, records = jax.tree.map(lambda array: array[None], (valid, records))

                valid, records = jax.device_get((valid, records))
                for row, (episode_index, episode) in enumerate(episodes):
                    episode_evaluation = _build_episode_evaluation(
                        evaluation_seed=seed,
                        episode_index=episode_index,
                        metadata=episode.metadata,
                        valid=np.asarray(valid[row], dtype=np.bool_),
                        records=jax.tree.map(lambda array: array[row], records),
                        agent_name_map=agent_name_map,
                        global_name_map=global_name_map,
                        violation_eps=violation_eps,
                        constraint_mode=constraint_mode,
                    )
                    current_seed_evaluations.append(episode_evaluation)
                    all_episode_evaluations.append(episode_evaluation)

        if not current_seed_evaluations:
            raise ValueError("episode_batches must contain at least one episode.")
        if len(current_seed_evaluations) != len(reference_metadata):
            raise ValueError(
                "episode_batches must yield the same episode count for every "
                "evaluation seed."
            )
        episodes_for_seed = tuple(current_seed_evaluations)
        seed_evaluations.append(
            SeedEvaluation(
                seed=seed,
                episodes=episodes_for_seed,
                aggregate=_aggregate_episodes(episodes_for_seed),
                wall_time_seconds=float(time.perf_counter() - seed_start_time),
            )
        )

    return EvaluationResult(
        mode=mode,
        constraint_mode=constraint_mode,
        deterministic=deterministic,
        information_set=information_set,
        kpi_denominator_policy=(
            "Only active transitions enter cost and solver denominators; "
            "constraint denominators include only entries explicitly marked "
            "applicable by the environment."
        ),
        evaluation_seeds=seeds,
        per_seed=tuple(seed_evaluations),
        aggregate=_aggregate_episodes(tuple(all_episode_evaluations)),
        wall_time_seconds=float(time.perf_counter() - start_time),
    )


def aggregate_metrics(aggregate: AggregateEvaluation) -> dict[str, float]:
    """Flatten one evaluation aggregate into the shared metrics schema."""
    metrics = {
        "economic_cost_mean": aggregate.economic_cost_mean,
        "economic_cost_median": aggregate.economic_cost_median,
        "economic_cost_std": aggregate.economic_cost_std,
        "normalized_constraint_violation_mean": (
            aggregate.normalized_constraint_violation_mean
        ),
        "terminated_count": float(aggregate.terminated_count),
        "truncated_count": float(aggregate.truncated_count),
    }
    if aggregate.episode_return_mean is not None:
        metrics["episode_return_mean"] = aggregate.episode_return_mean
    for scope, constraints in (
        ("agent", aggregate.agent_constraints),
        ("global", aggregate.global_constraints),
    ):
        for name, values in constraints.items():
            metrics[f"{scope}/{name}/frequency"] = values.frequency
            metrics[f"{scope}/{name}/mean_episode_magnitude"] = (
                values.mean_episode_magnitude
            )
            metrics[f"{scope}/{name}/mean_episode_normalized_magnitude"] = (
                values.mean_episode_normalized_magnitude
            )
    for name, values in aggregate.solvers.items():
        metrics[f"solver/{name}/failure_frequency"] = values.failure_frequency
        metrics[f"solver/{name}/nonfinite_residual_count"] = float(
            values.nonfinite_residual_count
        )
        if values.residual_mean is not None:
            metrics[f"solver/{name}/residual_mean"] = values.residual_mean
        if values.residual_max is not None:
            metrics[f"solver/{name}/residual_max"] = values.residual_max
    return metrics
