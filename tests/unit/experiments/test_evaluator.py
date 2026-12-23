from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import struct

from sageflex.algorithms.api import PolicyDiagnostics
from sageflex.agents.batching import array_policy_time_step
from sageflex.data.scenario import EpisodeBatchWithMetadata, EpisodeMetadata
from sageflex.envs.types import ConstraintValues, StepCosts, TimeStep
from sageflex.evaluation.policy import FixedPolicy, aggregate_metrics, evaluate_policy


@struct.dataclass
class _ToyState:
    t: jax.Array  # int32 scalar
    physical: jax.Array  # float32 (1,)


@struct.dataclass
class _RecurrentPolicyState:
    episode_count: jax.Array  # int32 scalar
    step_count: jax.Array  # int32 scalar


@struct.dataclass
class _RecurrentToyPolicy:
    diagnostic_names = ("step_count",)

    def initial_state(self, batch_shape):
        assert batch_shape == ()
        return _RecurrentPolicyState(
            episode_count=jnp.asarray(0, dtype=jnp.int32),
            step_count=jnp.asarray(0, dtype=jnp.int32),
        )

    def prepare_episode(self, policy_state, context):
        del context
        return policy_state.replace(
            episode_count=policy_state.episode_count + jnp.int32(1)
        )

    def reset(self, policy_state, episode_start):
        return policy_state.replace(
            step_count=jnp.where(
                episode_start,
                jnp.int32(0),
                policy_state.step_count,
            )
        )

    def act_arrays(self, policy_state, time_step, key, *, deterministic):
        del time_step
        action = policy_state.episode_count.astype(
            jnp.float32
        ) * 10.0 + policy_state.step_count.astype(jnp.float32)
        if not deterministic:
            action += jax.random.uniform(
                key,
                shape=(),
                minval=-0.5,
                maxval=0.5,
                dtype=jnp.float32,
            )
        next_state = policy_state.replace(
            step_count=policy_state.step_count + jnp.int32(1)
        )
        return (
            action[None],
            next_state,
            PolicyDiagnostics(agent_diagnostics=action.reshape((1, 1))),
        )


class _ToyEnv:
    episode_length = 3
    agents = ["agent_0"]
    num_agents = 1
    physical_state_fields = ("physical",)
    agent_constraint_names = ["local_limit"]
    agent_constraint_denoms = {"local_limit": 1.0}
    global_constraint_names = ["global_limit"]
    agent_constraint_specs = (
        SimpleNamespace(name="local_limit", raw_name="local_limit_kW"),
    )
    global_constraint_raw_names = {"global_limit": "global_limit_kW"}

    def reset_env(self, key, episode_step, init_state_arrays=None):
        if init_state_arrays is None:
            state, time_step = self.reset(key, episode_step)
        else:
            state, time_step = self.reset_from_state(key, episode_step, init_state_arrays)
        return state, array_policy_time_step(time_step, tuple(self.agents))

    def step_arrays_with_telemetry(self, key, state, actions, next_episode_step):
        state, time_step, telemetry = self.step_with_telemetry(
            key, state, {"agent_0": actions}, next_episode_step
        )
        return state, array_policy_time_step(time_step, tuple(self.agents)), telemetry

    def _time_step(self, *, signal, action, truncated):
        local_violation = jnp.maximum(action - 15.0, 0.0)[None]
        global_violation = jnp.maximum(action - 25.0, 0.0)
        agent_true = jnp.ones((1,), dtype=jnp.bool_)
        scalar_true = jnp.asarray(True, dtype=jnp.bool_)
        constraints = ConstraintValues(
            normalised_agent_violations={"local_limit": local_violation},
            raw_agent_violations={"local_limit_kW": local_violation},
            normalised_global_violations={"global_limit": global_violation},
            raw_global_violations={"global_limit_kW": global_violation},
            normalised_agent_margins={"local_limit": local_violation},
            raw_agent_margins={"local_limit_kW": local_violation},
            normalised_global_margins={"global_limit": global_violation},
            raw_global_margins={"global_limit_kW": global_violation},
            agent_applicability={"local_limit": agent_true},
            global_applicability={"global_limit": scalar_true},
        )
        return TimeStep(
            observations={"agent_0": signal.reshape((1,))},
            global_observation=signal.reshape((1,)),
            rewards={"agent_0": jnp.asarray(0.0, dtype=jnp.float32)},
            first=jnp.asarray(False, dtype=jnp.bool_),
            terminated=jnp.asarray(False, dtype=jnp.bool_),
            truncated=jnp.asarray(truncated, dtype=jnp.bool_),
            discount=jnp.asarray(1.0, dtype=jnp.float32),
            costs=StepCosts(
                normalised_agent=jnp.zeros((1,), dtype=jnp.float32),
                raw_agent=jnp.zeros((1,), dtype=jnp.float32),
                normalised_global_extra=jnp.asarray(0.0, dtype=jnp.float32),
                raw_global_extra=jnp.asarray(0.0, dtype=jnp.float32),
            ),
            constraints=constraints,
        )

    def reset(self, key, episode_step):
        del key
        signal = episode_step["agent"]["signal"][0]
        state = _ToyState(
            t=jnp.asarray(0, dtype=jnp.int32),
            physical=jnp.zeros((1,), dtype=jnp.float32),
        )
        time_step = self._time_step(
            signal=signal,
            action=jnp.asarray(0.0, dtype=jnp.float32),
            truncated=False,
        ).replace(first=jnp.asarray(True, dtype=jnp.bool_))
        return state, time_step

    def reset_from_state(self, key, episode_step, init_state_arrays):
        del key
        signal = episode_step["agent"]["signal"][0]
        state = _ToyState(
            t=jnp.asarray(0, dtype=jnp.int32),
            physical=jnp.asarray(init_state_arrays[0], dtype=jnp.float32),
        )
        time_step = self._time_step(
            signal=signal,
            action=jnp.asarray(0.0, dtype=jnp.float32),
            truncated=False,
        ).replace(first=jnp.asarray(True, dtype=jnp.bool_))
        return state, time_step

    def step_with_telemetry(self, key, state, actions, next_episode_step):
        del key
        action = actions["agent_0"][0]
        physical = state.physical + jnp.ones((1,), dtype=jnp.float32)
        next_t = state.t + jnp.int32(1)
        signal = next_episode_step["agent"]["signal"][0]
        time_step = self._time_step(
            signal=signal,
            action=action,
            truncated=next_t >= self.episode_length,
        )
        economic_cost = physical[0] + action
        time_step = time_step.replace(
            costs=time_step.costs.replace(raw_agent=economic_cost.reshape((1,)))
        )
        telemetry = {
            "network_solver_converged": action < 21.0,
            "network_solver_residual": jnp.abs(action) / 100.0,
            "unused_device_array": jnp.ones((32,), dtype=jnp.float32),
        }
        return _ToyState(t=next_t, physical=physical), time_step, telemetry


class _StreamingToyEnv(_ToyEnv):
    def __init__(self, events):
        self.events = events

    def reset(self, key, episode_step):
        self.events.append("reset")
        return super().reset(key, episode_step)


class _InapplicableToyEnv(_ToyEnv):
    """Emit positive constraint values that are explicitly inapplicable."""

    def _time_step(self, *, signal, action, truncated):
        time_step = super()._time_step(
            signal=signal,
            action=action,
            truncated=truncated,
        )
        local = jnp.full((1,), 7.0, dtype=jnp.float32)
        global_ = jnp.asarray(9.0, dtype=jnp.float32)
        constraints = time_step.constraints.replace(
            normalised_agent_violations={"local_limit": local},
            raw_agent_violations={"local_limit_kW": local},
            normalised_global_violations={"global_limit": global_},
            raw_global_violations={"global_limit_kW": global_},
            normalised_agent_margins={"local_limit": local},
            raw_agent_margins={"local_limit_kW": local},
            normalised_global_margins={"global_limit": global_},
            raw_global_margins={"global_limit_kW": global_},
            agent_applicability={"local_limit": jnp.zeros((1,), dtype=jnp.bool_)},
            global_applicability={"global_limit": jnp.asarray(False, dtype=jnp.bool_)},
        )
        return time_step.replace(constraints=constraints)


class _EarlyTerminationToyEnv(_ToyEnv):
    """Terminate after one transition inside the fixed-length scan."""

    def step_with_telemetry(self, key, state, actions, next_episode_step):
        next_state, time_step, telemetry = super().step_with_telemetry(
            key,
            state,
            actions,
            next_episode_step,
        )
        return (
            next_state,
            time_step.replace(
                terminated=next_state.t >= jnp.int32(1),
                truncated=jnp.asarray(False, dtype=jnp.bool_),
            ),
            telemetry,
        )


class _UnconstrainedToyEnv(_ToyEnv):
    agent_constraint_names = []
    global_constraint_names = []
    agent_constraint_specs = ()
    global_constraint_raw_names = {}

    def _time_step(self, *, signal, action, truncated):
        time_step = super()._time_step(
            signal=signal,
            action=action,
            truncated=truncated,
        )
        empty_constraints = ConstraintValues(
            normalised_agent_violations={},
            raw_agent_violations={},
            normalised_global_violations={},
            raw_global_violations={},
            normalised_agent_margins={},
            raw_agent_margins={},
            normalised_global_margins={},
            raw_global_margins={},
            agent_applicability={},
            global_applicability={},
        )
        return time_step.replace(constraints=empty_constraints)


def _episode_batch(*metadata: EpisodeMetadata) -> EpisodeBatchWithMetadata:
    batch_size = len(metadata)
    profiles = jnp.arange(
        batch_size * _ToyEnv.episode_length,
        dtype=jnp.float32,
    ).reshape((batch_size, 1, _ToyEnv.episode_length))
    return EpisodeBatchWithMetadata(
        profiles={"agent": {"signal": profiles}},
        metadata=metadata,
    )


def _metadata(block_id: int, start: int) -> EpisodeMetadata:
    return EpisodeMetadata(
        source_block_id=block_id,
        timeline_start=start,
        timeline_end=start + 2,
        manifest_step=1,
    )


def test_fixed_policy_runs_consecutive_episodes_through_the_evaluator():
    result = evaluate_policy(
        _ToyEnv(), FixedPolicy(jnp.asarray([2.], dtype=jnp.float32), None),
        [_episode_batch(_metadata(0, 0), _metadata(1, 3))],
        evaluation_seeds=(4,), batch_size=2,
    )
    assert [episode.economic_cost for episode in result.per_seed[0].episodes] == [12., 12.]
    assert result.aggregate.truncated_count == 2


def test_fixed_policy_preserves_batched_heterogeneous_action_layouts():
    metadata = SimpleNamespace(
        agent_names=('battery', 'two_controls'),
        action_specs=(SimpleNamespace(shape=(1,)), SimpleNamespace(shape=(2,))),
    )
    _, time_step = _ToyEnv().reset(jax.random.PRNGKey(0), {'agent': {'signal': jnp.zeros(1)}})
    time_step = time_step.replace(costs=time_step.costs.replace(raw_agent=jnp.zeros((4, 2))))
    for dtype in (jnp.float32, jnp.int32):
        policy = FixedPolicy(jnp.asarray([0, 1, 2], dtype=dtype), metadata)
        actions, state, diagnostics = jax.jit(lambda step: policy.act(
            (), step, jax.random.PRNGKey(1), deterministic=True))(time_step)
        np.testing.assert_array_equal(actions['battery'], np.zeros((4, 1)))
        np.testing.assert_array_equal(actions['two_controls'], np.tile([1, 2], (4, 1)))
        assert actions['two_controls'].dtype == dtype
        assert diagnostics.agent_diagnostics.shape == (2, 4, 0)
        assert state == ()


def test_recurrent_policy_lifecycle_and_physical_kpis():
    result = evaluate_policy(
        _ToyEnv(),
        _RecurrentToyPolicy(),
        [_episode_batch(_metadata(0, 0), _metadata(1, 3))],
        evaluation_seeds=(4,),
    )

    episodes = result.per_seed[0].episodes
    assert [episode.economic_cost for episode in episodes] == [39.0, 69.0]
    assert [episode.source_block_id for episode in episodes] == [0, 1]
    assert [episode.timeline_start for episode in episodes] == [0, 3]
    assert [episode.timeline_end for episode in episodes] == [2, 5]
    assert [episode.manifest_step for episode in episodes] == [1, 1]
    assert result.information_set == "current_observation"
    assert result.aggregate.truncated_count == 2
    assert result.aggregate.terminated_count == 0
    local = result.aggregate.agent_constraints["local_limit"]
    assert local.violation_events == 3
    assert local.applicable_events == 6
    assert local.frequency == 0.5
    assert local.mean_episode_magnitude == 9.0
    solver = result.aggregate.solvers["network"]
    assert solver.failure_count == 2
    assert solver.observation_count == 6
    assert solver.residual_max == pytest.approx(0.22)


def test_inapplicable_constraint_values_do_not_enter_kpis():
    result = evaluate_policy(
        _InapplicableToyEnv(),
        _RecurrentToyPolicy(),
        [_episode_batch(_metadata(0, 0))],
        evaluation_seeds=(0,),
    )

    for constraint in (
        result.aggregate.agent_constraints["local_limit"],
        result.aggregate.global_constraints["global_limit"],
    ):
        assert constraint.violation_events == 0
        assert constraint.applicable_events == 0
        assert constraint.frequency == 0.0
        assert constraint.mean_episode_magnitude == 0.0
        assert constraint.mean_episode_normalized_magnitude == 0.0


def test_normalized_component_magnitudes_match_total_not_raw_units():
    class ScaledConstraintsEnv(_ToyEnv):
        def _time_step(self, **kwargs):
            time_step = super()._time_step(**kwargs)
            constraints = time_step.constraints
            return time_step.replace(
                constraints=constraints.replace(
                    normalised_agent_violations={
                        name: violation / 10.0
                        for name, violation in constraints.normalised_agent_violations.items()
                    },
                    normalised_global_violations={
                        name: violation / 20.0
                        for name, violation in constraints.normalised_global_violations.items()
                    },
                )
            )

    result = evaluate_policy(
        ScaledConstraintsEnv(),
        _RecurrentToyPolicy(),
        [_episode_batch(_metadata(0, 0), _metadata(1, 3), _metadata(2, 6))],
        evaluation_seeds=(4,),
    )
    for episode in result.per_seed[0].episodes:
        local = episode.agent_constraints["local_limit"]
        global_ = episode.global_constraints["global_limit"]
        assert local.normalized_cumulative_magnitude == pytest.approx(
            local.cumulative_magnitude / 10.0
        )
        assert global_.normalized_cumulative_magnitude == pytest.approx(
            global_.cumulative_magnitude / 20.0
        )
        assert episode.normalized_constraint_violation == pytest.approx(
            local.normalized_cumulative_magnitude
            + global_.normalized_cumulative_magnitude
        )
    local = result.aggregate.agent_constraints["local_limit"]
    global_ = result.aggregate.global_constraints["global_limit"]
    assert result.aggregate.normalized_constraint_violation_mean == pytest.approx(
        local.mean_episode_normalized_magnitude
        + global_.mean_episode_normalized_magnitude
    )
    assert (
        aggregate_metrics(result.aggregate)[
            "global/global_limit/mean_episode_normalized_magnitude"
        ]
        == global_.mean_episode_normalized_magnitude
    )


def test_early_termination_excludes_fixed_horizon_filler_rows():
    result = evaluate_policy(
        _EarlyTerminationToyEnv(),
        _RecurrentToyPolicy(),
        [_episode_batch(_metadata(0, 0))],
        evaluation_seeds=(0,),
    )

    episode = result.per_seed[0].episodes[0]
    assert episode.step_count == 1
    assert episode.economic_cost == 11.0
    assert episode.terminated
    assert not episode.truncated
    assert episode.agent_constraints["local_limit"].applicable_events == 1
    assert (
        episode.agent_constraints["local_limit"].normalized_cumulative_magnitude == 0.0
    )
    assert episode.solvers["network"].observation_count == 1


def test_zero_constraint_schema_produces_empty_kpi_mappings():
    result = evaluate_policy(
        _UnconstrainedToyEnv(),
        _RecurrentToyPolicy(),
        [_episode_batch(_metadata(0, 0))],
        evaluation_seeds=(0,),
    )

    assert result.aggregate.agent_constraints == {}
    assert result.aggregate.global_constraints == {}


def test_multi_seed_results_are_reproducible_and_aggregated():
    kwargs = dict(
        env=_ToyEnv(),
        policy=_RecurrentToyPolicy(),
        episode_batches=[_episode_batch(_metadata(0, 0))],
        evaluation_seeds=(3, 7),
        deterministic=False,
    )
    first = evaluate_policy(**kwargs)
    second = evaluate_policy(**kwargs)

    first_costs = [item.aggregate.economic_cost_mean for item in first.per_seed]
    second_costs = [item.aggregate.economic_cost_mean for item in second.per_seed]
    assert first_costs == second_costs
    assert first_costs[0] != first_costs[1]
    assert first.aggregate.economic_cost_mean == pytest.approx(np.mean(first_costs))
    assert first.evaluation_seeds == (3, 7)
    assert all(item.wall_time_seconds > 0.0 for item in first.per_seed)
    assert first.wall_time_seconds >= sum(
        item.wall_time_seconds for item in first.per_seed
    )


@pytest.mark.parametrize("environment_class", (_ToyEnv, _EarlyTerminationToyEnv))
def test_compiled_episode_batches_preserve_rng_state_and_exact_tail(environment_class):
    """Five episodes in 2+2+1 calls retain stochastic and recurrent semantics."""
    kwargs = dict(
        env=environment_class(),
        policy=_RecurrentToyPolicy(),
        episode_batches=[_episode_batch(*(_metadata(i, 3 * i) for i in range(5)))],
        evaluation_seeds=(3, 7),
        deterministic=False,
    )
    sequential = evaluate_policy(**kwargs, batch_size=1)
    batched = evaluate_policy(**kwargs, batch_size=2)
    assert sequential.aggregate == batched.aggregate
    for expected, actual in zip(sequential.per_seed, batched.per_seed, strict=True):
        assert expected.episodes == actual.episodes


def test_scenario_factory_reopens_and_streams_batches_for_each_seed():
    events = []

    def scenario_factory():
        events.append("factory")

        def batches():
            events.append("yield_0")
            yield _episode_batch(_metadata(0, 0))
            # The first episode must be evaluated before requesting the next.
            assert env.completed_steps > 0
            events.append("yield_1")
            yield _episode_batch(_metadata(1, 3))

        return batches()

    env = _StreamingToyEnv(events)
    env.completed_steps = 0
    original_step = env.step_arrays_with_telemetry

    def observed_step(*args):
        env.completed_steps += 1
        return original_step(*args)

    env.step_arrays_with_telemetry = observed_step
    result = evaluate_policy(
        env,
        _RecurrentToyPolicy(),
        scenario_factory,
        evaluation_seeds=(1, 2),
    )

    assert [event for event in events if event != "reset"] == [
        "factory",
        "yield_0",
        "yield_1",
        "factory",
        "yield_0",
        "yield_1",
    ]
    assert result.aggregate.episode_count == 4
    assert result.aggregate.step_count == 12
    for seed in result.per_seed:
        assert [episode.economic_cost for episode in seed.episodes] == [39.0, 69.0]


@pytest.mark.parametrize("has_gap", (False, True))
def test_evaluation_closes_each_scenario_reader_even_on_failure(has_gap):
    opened_readers = []
    closed_readers = []

    def batches(reader_index):
        try:
            yield _episode_batch(_metadata(0, 0))
            if has_gap:
                raise ValueError("scenario read failed")
            yield _episode_batch(_metadata(2 if has_gap else 1, 3))
            yield _episode_batch(_metadata(3 if has_gap else 2, 6))
        finally:
            closed_readers.append(reader_index)

    class ScenarioSource:
        def __iter__(self):
            reader = batches(len(opened_readers))
            opened_readers.append(reader)
            return reader

    try:
        if has_gap:
            # Keep the exception (as a notebook does) so GC cannot hide a leak.
            with pytest.raises(ValueError, match="scenario read failed") as failure:
                evaluate_policy(
                    _ToyEnv(),
                    _RecurrentToyPolicy(),
                    ScenarioSource,
                    evaluation_seeds=(1, 2),
                    mode="chronological_carry",
                )
            assert failure.value is not None
            expected_readers = 1
        else:
            evaluation = evaluate_policy(
                _ToyEnv(),
                _RecurrentToyPolicy(),
                ScenarioSource,
                evaluation_seeds=(1, 2),
                mode="chronological_carry",
            )
            assert evaluation.aggregate.episode_count == 6
            expected_readers = 2
        assert len(opened_readers) == expected_readers
        assert closed_readers == list(range(expected_readers))
        assert all(reader.gi_frame is None for reader in opened_readers)
    finally:
        for reader in opened_readers:
            reader.close()


def test_chronological_carry_accepts_adjacent_metadata_and_carries_state():
    result = evaluate_policy(
        _ToyEnv(),
        _RecurrentToyPolicy(),
        [
            _episode_batch(_metadata(0, 0)),
            _episode_batch(_metadata(1, 3)),
        ],
        evaluation_seeds=(0,),
        mode="chronological_carry",
    )

    assert [episode.economic_cost for episode in result.per_seed[0].episodes] == [
        39.0,
        78.0,
    ]
    assert result.mode == "chronological_carry"


def test_chronological_carry_rejects_time_skipped_by_early_termination():
    env = _EarlyTerminationToyEnv()
    policy = _RecurrentToyPolicy()
    first = _episode_batch(_metadata(0, 0))
    # A final partial episode is reportable; the gap arises only if we carry on.
    partial = evaluate_policy(
        env,
        policy,
        [first],
        evaluation_seeds=(0,),
        mode="chronological_carry",
    )
    assert partial.per_seed[0].episodes[0].step_count == 1
    with pytest.raises(ValueError, match="ended early.*1/3.*unsimulated time"):
        evaluate_policy(
            env,
            policy,
            [first, _episode_batch(_metadata(1, 3))],
            evaluation_seeds=(0,),
            mode="chronological_carry",
        )


def test_evaluation_respects_independent_segments_across_batches():
    first = replace(_metadata(0, 0), independent_segment_id=0)
    next_segment = replace(_metadata(1, 3), independent_segment_id=1)
    batches = [_episode_batch(first), _episode_batch(next_segment)]
    independent = evaluate_policy(
        _ToyEnv(),
        _RecurrentToyPolicy(),
        batches,
        evaluation_seeds=(0,),
        mode="independent",
    )
    assert independent.aggregate.episode_count == 2
    with pytest.raises(ValueError, match="independent source segments"):
        evaluate_policy(
            _ToyEnv(), _RecurrentToyPolicy(), batches,
            evaluation_seeds=(0,), mode="chronological_carry",
        )
    with pytest.raises(ValueError, match="not contiguous"):
        evaluate_policy(
            _ToyEnv(), _RecurrentToyPolicy(), [_episode_batch(_metadata(0, 0), _metadata(2, 6))],
            evaluation_seeds=(0,), mode="chronological_carry",
        )
    within_segment = evaluate_policy(
        _ToyEnv(),
        _RecurrentToyPolicy(),
        [
            _episode_batch(first),
            _episode_batch(replace(next_segment, independent_segment_id=0)),
        ],
        evaluation_seeds=(0,),
        mode="chronological_carry",
    )
    assert [
        episode.economic_cost for episode in within_segment.per_seed[0].episodes
    ] == [39.0, 78.0]
