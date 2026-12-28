"""Policy-native evaluation with explicit episode-state semantics."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from itertools import islice
import time
from typing import TYPE_CHECKING, Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from sageflex.algorithms.api import (
    PolicyDiagnostics,
    PolicyEpisodeContext,
    Policy,
    align_constraint_weights,
)
from sageflex.agents.batching import agent_action_dict
from sageflex.algorithm_tools.rollout import (
    slice_episode_step,
)
from sageflex.data.scenario import EpisodeBatchWithMetadata, EpisodeMetadata
from sageflex.env_tools.interface import SAGEflexEnv
from sageflex.evaluation.rollouts import scan_policy_episode

if TYPE_CHECKING:
    from sageflex.evaluation.validation import ValidationSelection


EvaluationMode = Literal["independent", "chronological_carry"]
EpisodeBatchSource = (
    Sequence[EpisodeBatchWithMetadata]
    | Callable[[], Iterable[EpisodeBatchWithMetadata]]
)


@struct.dataclass
class FixedPolicy:
    """Repeat a fixed action vector for baseline evaluation.

    Parameters
    ----------
    actions : jax.Array
        Flat agent-order actions, shape ``(sum(U_agent),)``. Use float32
        for continuous controls and int32 for categorical action indices.
        Values are policy commands, not applied device power.
    metadata : EnvironmentMetadata or None
        The environment's action layout for the agent-dictionary ``act``
        method. Array-only evaluation may pass ``None``.

    Notes
    -----
    The action vector is a dynamic PyTree leaf; metadata is static. The policy
    has empty state and no diagnostics. It ignores observations and random
    keys, supports JIT and vmap, and does not clip or convert the commands.
    Zero commands do not necessarily mean zero device power.
    """

    actions: jax.Array
    metadata: Any = struct.field(pytree_node=False)
    diagnostic_names = ()

    def initial_state(self, batch_shape):
        return ()

    def prepare_episode(self, state, context):
        return state

    def reset(self, state, episode_start):
        return state

    def act_arrays(self, state, time_step, key, *, deterministic):
        batch_shape = time_step.costs.raw_agent.shape[:-1]
        actions = jnp.broadcast_to(self.actions, (*batch_shape, self.actions.shape[-1]))
        diagnostics = PolicyDiagnostics(jnp.empty(
            (time_step.costs.raw_agent.shape[-1], *batch_shape, 0), dtype=jnp.float32))
        return actions, state, diagnostics

    def act(self, state, time_step, key, *, deterministic):
        actions, state, diagnostics = self.act_arrays(
            state, time_step, key, deterministic=deterministic)
        return agent_action_dict(actions, self.metadata), state, diagnostics


@dataclass(frozen=True, slots=True)
class EpisodeConstraintKPI:
    """Raw-unit events and normalized learning magnitudes in one episode."""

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
    """Episode and transition summaries for one seed or all evaluation seeds.

    Attributes
    ----------
    episode_count, step_count : int
        Completed evaluated episodes and active transitions.
    episode_return_mean : float or None
        Mean episode return with the evaluation's constraint objective.
    economic_cost_total : float
        Sum of physical costs across evaluated episodes, in GBP for built-ins.
    economic_cost_mean, economic_cost_median, economic_cost_std : float
        Per-episode physical cost summaries; std uses the population denominator.
    normalized_constraint_violation_mean : float
        Mean episode sum of normalized violation magnitudes. Not an event rate
        or a common dimensionless physical quantity.
    terminated_count, truncated_count : int
        Episode counts for the corresponding boundary flags.
    agent_constraints, global_constraints : mapping of str to AggregateConstraintKPI
        Per-constraint event counts, frequencies, mean physical magnitude and
        mean normalized episode magnitude.
    solvers : mapping of str to SolverKPI
        Failures and residual summaries per physical solver.
    """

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
    """Host-side report returned by ``sageflex.evaluate``.

    Attributes
    ----------
    mode : {'independent', 'chronological_carry'}
        Physical reset/state-carry protocol used for each evaluation seed.
    primal_dual : bool
        Primal-dual policies report cost and violations without a fixed-penalty return.
    deterministic : bool
        Whether policy inference used deterministic actions.
    information_set : str
        Recorded policy information convention.
    kpi_denominator_policy : str
        Recorded rule for counting applicable constraint opportunities.
    evaluation_seeds : tuple of int
        Seeds used for reset and policy randomness, not split membership.
    per_seed : tuple of SeedEvaluation
        Episode records and aggregates for each seed, in supplied seed order.
    aggregate : AggregateEvaluation
        Summary across all evaluated episodes and seeds.
    wall_time_seconds : float
        Elapsed seconds measured by the policy evaluator, not full process
        startup, run reconstruction or report-writing time.
    """

    mode: EvaluationMode
    primal_dual: bool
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
class _ConstraintStep:
    """Per-step sums and counts; no agent-sized arrays leave the scan."""

    raw_magnitude: jax.Array
    normalized_magnitude: jax.Array
    violation_events: jax.Array
    applicable_events: jax.Array


@struct.dataclass
class _RolloutStep:
    """Small device-side evaluation record emitted for each transition."""

    economic_cost: jax.Array  # float32 scalar
    return_component: jax.Array  # float32 scalar
    normalized_constraint_violation: jax.Array  # float32 scalar
    agent_constraints: dict[str, _ConstraintStep]
    global_constraints: dict[str, _ConstraintStep]
    terminated: jax.Array  # bool scalar
    truncated: jax.Array  # bool scalar
    solver_telemetry: dict[str, jax.Array]  # scalar convergence/residual leaves


def _event_frequency(violations: int, applicable: int) -> float:
    if applicable == 0:
        return 0.0
    return float(violations / applicable)


def _iter_episodes(
    episode_batches: Iterable[EpisodeBatchWithMetadata],
) -> Iterator[_EpisodeInput]:
    for batch in episode_batches:
        for row, metadata in enumerate(batch.metadata):
            profiles = jax.tree.map(lambda values: values[row], batch.profiles)
            yield _EpisodeInput(profiles=profiles, metadata=metadata)


@contextmanager
def _open_episode_batches(
    source: EpisodeBatchSource,
) -> Iterator[Iterator[EpisodeBatchWithMetadata]]:
    """Own one reader per seed, including when evaluation raises or is cancelled."""
    batch_iterator = iter(source() if callable(source) else source)
    try:
        yield batch_iterator
    finally:
        close = getattr(batch_iterator, "close", None)
        if close is not None:
            close()


@lru_cache(maxsize=16)
def _build_rollout(
    env: SAGEflexEnv,
    deterministic: bool,
    primal_dual: bool,
    agent_constraint_penalties: tuple[float, ...],
    global_constraint_penalties: tuple[float, ...],
    violation_eps: float,
):
    """Compile one episode scan while keeping host metadata outside JAX.

    Equivalent Python control flow is: act, step, and record while the episode
    is active; after termination, preserve every carry and mark fixed-horizon
    scan rows invalid. This retains one static ``T``-step JAX program without
    allowing filler rows to change policy, physical, or RNG state.
    """

    agent_penalties = jnp.asarray(agent_constraint_penalties, dtype=jnp.float32)
    global_penalties = jnp.asarray(global_constraint_penalties, dtype=jnp.float32)
    agent_raw_names = {spec.name: spec.raw_name for spec in env.agent_constraint_specs}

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
        magnitude_dtype = jnp.float64 if jax.config.x64_enabled else jnp.float32

        def record_step(
            previous_state, next_state, candidate_time_step, actions, telemetry
        ):
            del previous_state, next_state, actions
            economic_cost = (
                jnp.sum(candidate_time_step.costs.raw_agent)
                + candidate_time_step.costs.raw_global_extra
            ).astype(jnp.float32)
            base_rewards = candidate_time_step.rewards
            constraint_penalty = jnp.zeros_like(base_rewards)
            normalized_constraint_violation = jnp.asarray(0.0, dtype=jnp.float32)
            agent_constraints = {}
            global_constraints = {}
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
                applies = candidate_time_step.constraints.agent_applicability[name]
                raw = candidate_time_step.constraints.raw_agent_violations[
                    agent_raw_names[name]
                ]
                agent_constraints[name] = _ConstraintStep(
                    raw_magnitude=jnp.sum(
                        jnp.where(applies, raw, 0.0), dtype=magnitude_dtype
                    ),
                    normalized_magnitude=magnitude,
                    violation_events=jnp.count_nonzero(applies & (raw > violation_eps)),
                    applicable_events=jnp.count_nonzero(applies),
                )
                normalized_constraint_violation = (
                    normalized_constraint_violation + magnitude
                )
            global_penalty = jnp.asarray(0.0, dtype=jnp.float32)
            for index, name in enumerate(env.global_constraint_names):
                value = jnp.where(
                    candidate_time_step.constraints.global_applicability[name],
                    candidate_time_step.constraints.normalised_global_violations[name],
                    0.0,
                )
                global_penalty = global_penalty + value * global_penalties[index]
                applies = candidate_time_step.constraints.global_applicability[name]
                raw = candidate_time_step.constraints.raw_global_violations[
                    env.global_constraint_raw_names[name]
                ]
                global_constraints[name] = _ConstraintStep(
                    raw_magnitude=jnp.where(applies, raw, 0.0),
                    normalized_magnitude=value,
                    violation_events=(applies & (raw > violation_eps)).astype(
                        jnp.int32
                    ),
                    applicable_events=applies.astype(jnp.int32),
                )
                normalized_constraint_violation = (
                    normalized_constraint_violation + value
                )
            if not primal_dual:
                base_rewards = (
                    base_rewards - (constraint_penalty + global_penalty) / 1000.0
                )
            return_component = jnp.mean(base_rewards).astype(jnp.float32)
            solver_telemetry = {
                name: value
                for name, value in telemetry.items()
                if name.endswith("_solver_converged")
                or name.endswith("_solver_residual")
            }
            return _RolloutStep(
                economic_cost=economic_cost,
                return_component=return_component,
                normalized_constraint_violation=normalized_constraint_violation,
                agent_constraints=agent_constraints,
                global_constraints=global_constraints,
                terminated=candidate_time_step.terminated,
                truncated=candidate_time_step.truncated,
                solver_telemetry=solver_telemetry,
            )

        final_carry, (valid, records) = scan_policy_episode(
            env,
            policy,
            state,
            time_step,
            policy_state,
            action_key,
            environment_key,
            profiles,
            deterministic=deterministic,
            record_step=record_step,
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

    return jax.jit(env.reset_env), rollout


def _constraint_episode_kpis(
    summaries: Mapping[str, _ConstraintStep],
    valid: np.ndarray,
) -> dict[str, EpisodeConstraintKPI]:
    results: dict[str, EpisodeConstraintKPI] = {}
    for name, summary in summaries.items():
        violation_events = int(
            np.sum(np.asarray(summary.violation_events)[valid], dtype=np.int64)
        )
        applicable_events = int(
            np.sum(np.asarray(summary.applicable_events)[valid], dtype=np.int64)
        )
        results[name] = EpisodeConstraintKPI(
            violation_events=violation_events,
            applicable_events=applicable_events,
            frequency=_event_frequency(violation_events, applicable_events),
            cumulative_magnitude=float(
                np.sum(np.asarray(summary.raw_magnitude)[valid], dtype=np.float64)
            ),
            normalized_cumulative_magnitude=float(
                np.sum(
                    np.asarray(summary.normalized_magnitude)[valid], dtype=np.float64
                )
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
        converged = np.asarray(telemetry[converged_name])
        residual = np.asarray(telemetry[residual_name])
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
    primal_dual: bool,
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
            if not primal_dual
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
            records.agent_constraints,
            valid,
        ),
        global_constraints=_constraint_episode_kpis(
            records.global_constraints,
            valid,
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
            mean_episode_normalized_magnitude=float(
                np.mean([value.normalized_cumulative_magnitude for value in values])
            ),
        )
    return results


def _aggregate_solvers(
    episodes: Sequence[EpisodeEvaluation],
) -> dict[str, SolverKPI]:
    solver_names = tuple(episodes[0].solvers)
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
    costs = np.asarray(
        [episode.economic_cost for episode in episodes], dtype=np.float64
    )
    episode_returns = [episode.episode_return for episode in episodes]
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
        normalized_constraint_violation_mean=float(np.mean(normalized_violations)),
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
    """Group episode calls to reduce host overhead without changing RNG order."""

    @jax.jit
    def rollout_batch(
        policy, policy_state, action_key, environment_key, profiles, contexts
    ):
        def episode_step(carry, episode_input):
            current_policy_state, current_action_key, current_environment_key = carry
            episode_profiles, context = episode_input
            current_policy_state = policy.prepare_episode(current_policy_state, context)
            current_policy_state = policy.reset(current_policy_state, jnp.asarray(True))
            current_environment_key, reset_key = jax.random.split(
                current_environment_key
            )
            initial_step = slice_episode_step(episode_profiles, 0)
            state, time_step = env.reset_env(reset_key, initial_step)
            (
                _,
                next_policy_state,
                next_action_key,
                next_environment_key,
                valid,
                records,
            ) = rollout(
                policy,
                state,
                time_step,
                current_policy_state,
                current_action_key,
                current_environment_key,
                episode_profiles,
            )
            return (next_policy_state, next_action_key, next_environment_key), (
                valid,
                records,
            )

        return jax.lax.scan(
            episode_step,
            (policy_state, action_key, environment_key),
            (profiles, contexts),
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
    primal_dual: bool = False,
    constraint_penalties: Mapping[str, float] | None = None,
    batch_size: int = 1,
) -> EvaluationResult:
    """Evaluate a Policy over fixed scenarios and independent RNG seeds.

    ``independent`` resets physical state for every episode. The separately
    named ``chronological_carry`` mode carries only declared physical state.
    Supply adjacent episodes from one continuous source segment in that mode.
    Supply the same episodes for every evaluation seed.
    Policy state follows the Policy protocol in both modes: it is prepared and
    reset at every episode boundary, then carried through every active step.
    ``batch_size`` groups independent episodes into one compiled call, with
    sequential RNG/policy-state progression and an exact-size final batch.
    It does not parallelize episodes. Chronological carry and explicit initial
    physical states keep their single-episode reset boundary.
    Each seed opens one data iterator and closes it, when supported, on success,
    failure or cancellation. A caller-owned episode provider remains open.
    """
    seeds = tuple(evaluation_seeds)
    coefficients = {} if constraint_penalties is None else constraint_penalties
    constraint_names = (
        *env.agent_constraint_names,
        *env.global_constraint_names,
    )
    aligned_coefficients = align_constraint_weights(
        coefficients,
        constraint_names,
    )
    agent_constraint_count = len(env.agent_constraint_names)
    agent_penalties = aligned_coefficients[:agent_constraint_count]
    global_penalties = aligned_coefficients[agent_constraint_count:]
    reset, rollout = _build_rollout(
        env,
        deterministic,
        primal_dual,
        agent_penalties,
        global_penalties,
        violation_eps,
    )
    rollout_batch = _build_independent_batch_rollout(env, rollout)

    start_time = time.perf_counter()
    seed_evaluations: list[SeedEvaluation] = []
    all_episode_evaluations: list[EpisodeEvaluation] = []
    for seed in seeds:
        seed_start_time = time.perf_counter()
        base_key = jax.random.PRNGKey(seed)
        environment_key = jax.random.fold_in(base_key, 0)
        action_key = jax.random.fold_in(base_key, 1)
        policy_state = policy.initial_state(())
        previous_state: Any | None = None
        previous_metadata = None
        current_seed_evaluations: list[EpisodeEvaluation] = []

        with _open_episode_batches(episode_batches) as batch_stream:
            episode_stream = enumerate(_iter_episodes(batch_stream))
            episodes_per_call = (
                batch_size
                if mode == "independent" and initial_state_arrays is None
                else 1
            )
            while episodes := tuple(islice(episode_stream, episodes_per_call)):
                if current_seed_evaluations and mode == "chronological_carry":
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

                if mode == "chronological_carry":
                    metadata = episodes[0][1].metadata
                    if previous_metadata is not None:
                        metadata.require_continuation_of(previous_metadata)
                    previous_metadata = metadata

                if episodes_per_call > 1:
                    profiles = jax.tree.map(
                        lambda *rows: jnp.stack(rows),
                        *(episode.profiles for _, episode in episodes),
                    )
                    contexts = PolicyEpisodeContext(
                        episode_index=jnp.asarray(
                            [index for index, _ in episodes], dtype=jnp.int32
                        ),
                        source_block_id=jnp.asarray(
                            [
                                episode.metadata.source_block_id
                                for _, episode in episodes
                            ],
                            dtype=jnp.int32,
                        ),
                    )
                    (policy_state, action_key, environment_key), (valid, records) = (
                        rollout_batch(
                            policy,
                            policy_state,
                            action_key,
                            environment_key,
                            profiles,
                            contexts,
                        )
                    )
                else:
                    episode_index, episode = episodes[0]
                    context = PolicyEpisodeContext(
                        episode_index=jnp.asarray(episode_index, dtype=jnp.int32),
                        source_block_id=jnp.asarray(
                            episode.metadata.source_block_id, dtype=jnp.int32
                        ),
                    )
                    policy_state = policy.prepare_episode(policy_state, context)
                    policy_state = policy.reset(
                        policy_state, jnp.asarray(True, dtype=jnp.bool_)
                    )
                    environment_key, reset_key = jax.random.split(environment_key)
                    initial_step = slice_episode_step(episode.profiles, 0)
                    if mode == "chronological_carry" and previous_state is not None:
                        physical_state = _initial_physical_state(env, previous_state)
                        state, time_step = reset(
                            reset_key, initial_step, physical_state
                        )
                    elif initial_state_arrays is not None:
                        state, time_step = reset(
                            reset_key, initial_step, initial_state_arrays
                        )
                    else:
                        state, time_step = reset(reset_key, initial_step)
                    (
                        previous_state,
                        policy_state,
                        action_key,
                        environment_key,
                        valid,
                        records,
                    ) = rollout(
                        policy,
                        state,
                        time_step,
                        policy_state,
                        action_key,
                        environment_key,
                        episode.profiles,
                    )
                    valid, records = jax.tree.map(
                        lambda array: array[None], (valid, records)
                    )

                valid, records = jax.device_get((valid, records))
                for row, (episode_index, episode) in enumerate(episodes):
                    episode_evaluation = _build_episode_evaluation(
                        evaluation_seed=seed,
                        episode_index=episode_index,
                        metadata=episode.metadata,
                        valid=np.asarray(valid[row], dtype=np.bool_),
                        records=jax.tree.map(lambda array: array[row], records),
                        primal_dual=primal_dual,
                    )
                    current_seed_evaluations.append(episode_evaluation)
                    all_episode_evaluations.append(episode_evaluation)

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
        primal_dual=primal_dual,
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


def format_policy_metrics(aggregate: AggregateEvaluation | ValidationSelection) -> str:
    """Format the same per-episode means for validation and test reports."""
    lines = []
    if aggregate.episode_return_mean is not None:
        lines.append(f"Mean episode return: {aggregate.episode_return_mean:.6g}")
    lines.append(f"Mean economic cost: {aggregate.economic_cost_mean:.6g}")
    lines.append(
        "Mean normalized constraint violation: "
        f"{aggregate.normalized_constraint_violation_mean:.6g}"
    )
    return "\n".join(lines)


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
