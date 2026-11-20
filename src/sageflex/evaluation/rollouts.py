"""Collect transition-consistent telemetry for rollout visualizations."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from sageflex.algorithms.api import Policy, PolicyEpisodeContext
from sageflex.envs.types import TimeStep
from sageflex.algorithm_tools.rollout import (
    episode_next_time_indices,
    slice_episode_step,
)
from sageflex.networks.transmission_distribution import (
    TransmissionDistributionMeasurements,
)


@dataclass(frozen=True, slots=True)
class RolloutTrace:
    """Host-resident outputs from one selected episode.

    Every array leaf is time-major with leading shape ``(T_valid, ...)`` and
    preserves the dtype declared by the environment. ``states`` and
    ``time_steps`` retain their public PyTree types; telemetry is the one input
    consumed by all built-in visualizations.
    """

    episode_index: int
    actions: dict[str, np.ndarray]
    states: Any
    time_steps: Any
    telemetry: dict[str, np.ndarray]

    @property
    def num_steps(self) -> int:
        first_action = next(iter(self.actions.values()))
        return int(first_action.shape[0])


def _step_with_distribution_telemetry(
    env: Any,
    key: jax.Array,
    state: Any,
    actions: jax.Array,
    next_episode_step: Any,
) -> tuple[Any, Any, dict[str, jax.Array]]:
    """Step once and append full feeder arrays from that same network solve."""
    transition = env.step_env(
        key,
        state,
        actions,
        next_episode_step,
    )
    transition, time_step = env._complete_transition(state, transition)
    telemetry = env.telemetry(transition)
    network_measurements = transition.telemetry_context.power_flow_output.measurements
    measurements = (
        network_measurements.distribution
        if isinstance(network_measurements, TransmissionDistributionMeasurements)
        else network_measurements
    )
    telemetry = {
        **telemetry,
        "distribution_bus_voltage_pu": measurements.bus_voltage_pu,
        "distribution_line_current_A": measurements.line_current_A,
        "distribution_meter_voltage_pu": measurements.meter_voltage_pu,
    }
    if isinstance(network_measurements, TransmissionDistributionMeasurements):
        transmission = network_measurements.transmission
        telemetry["transmission_bus_voltage_pu"] = transmission.bus_voltage_pu
        telemetry["transmission_line_flow_MVA"] = transmission.line_flow_MVA
        if transmission.line_current_A is not None:
            telemetry["transmission_line_current_A"] = transmission.line_current_A
    return (
        transition.next_state,
        time_step,
        telemetry,
    )


def _host_time_slice(tree: Any, num_steps: int) -> Any:
    sliced = jax.tree.map(lambda values: values[:num_steps], tree)
    return jax.tree.map(
        np.asarray,
        jax.device_get(sliced),
    )


def _select_active(active: jax.Array, candidate: Any, previous: Any) -> Any:
    return jax.tree.map(
        lambda new, old: jnp.where(active, new, old),
        candidate,
        previous,
    )


def scan_policy_episode(
    env: Any,
    policy: Policy,
    state: Any,
    time_step: Any,
    policy_state: Any,
    action_key: jax.Array,
    environment_key: jax.Array,
    profiles: Any,
    *,
    deterministic: bool,
    record_step: Any,
    include_grid_telemetry: bool = False,
    environment_step_keys: jax.Array | None = None,
):
    """Run one full-physics episode and record a caller-selected PyTree.

    ``record_step(previous_state, next_state, time_step, actions, telemetry)``
    is a pure JAX function. It sees flat actions and ``ArrayTimeStep``. Its
    record gains a leading time axis; only active rows should be scored.
    Physical, policy and PRNG state stay unchanged after an episode ends.
    This function is eager-readable and composes with jit, vmap and scan.
    ``environment_step_keys`` can supply the learner's exact time-major PRNG
    keys for paired replay. Otherwise keys are split from ``environment_key``.
    """

    def step(carry, inputs):
        next_index, supplied_key = inputs
        previous, previous_step, controller, policy_key, physics_key, active = carry
        next_policy_key, step_policy_key = jax.random.split(policy_key)
        policy_input = previous_step.replace(
            observations=jnp.where(active, previous_step.observations, 0.0),
            global_observation=jnp.where(active, previous_step.global_observation, 0.0),
        )
        actions, next_controller, _ = policy.act_arrays(
            controller,
            policy_input,
            step_policy_key,
            deterministic=deterministic,
        )
        actions = jnp.where(active, actions, jnp.zeros_like(actions))
        if environment_step_keys is None:
            next_physics_key, step_key = jax.random.split(physics_key)
        else:
            next_physics_key, step_key = physics_key, supplied_key
        profile_step = slice_episode_step(profiles, next_index)
        if include_grid_telemetry:
            candidate, candidate_step, telemetry = _step_with_distribution_telemetry(
                env,
                step_key,
                previous,
                actions,
                profile_step,
            )
        else:
            candidate, candidate_step, telemetry = env.step_arrays_with_telemetry(
                step_key,
                previous,
                actions,
                profile_step,
            )
        record = record_step(previous, candidate, candidate_step, actions, telemetry)
        next_carry = (
            _select_active(active, candidate, previous),
            _select_active(active, candidate_step, previous_step),
            _select_active(active, next_controller, controller),
            jnp.where(active, next_policy_key, policy_key),
            jnp.where(active, next_physics_key, physics_key),
            active & ~(candidate_step.terminated | candidate_step.truncated),
        )
        return next_carry, (active, record)

    return jax.lax.scan(
        step,
        (state, time_step, policy_state, action_key, environment_key, jnp.bool_(True)),
        (episode_next_time_indices(
            num_steps=env.episode_length, episode_length=env.episode_length
        ), environment_step_keys),
    )


def collect_rollout(
    env: Any,
    action_function: Any,
    key: jax.Array,
    *,
    episode_index: int = 0,
    num_steps: int | None = None,
    init_state_arrays: tuple[jnp.ndarray, ...] | None = None,
    jit: bool = True,
    include_grid_telemetry: bool = False,
) -> RolloutTrace:
    """Collect one transition-consistent rollout for every visualization.

    ``action_function(time_step, state, key)`` returns ``(actions, next_key)``. The
    environment is stepped exactly once per requested transition. Terminal
    filler keeps the previous state and receives zero policy inputs, then is
    removed from the returned host trace. ``include_grid_telemetry=True`` adds
    distribution bus and line arrays for :mod:`sageflex.viz_tools.grid`; it requires
    the standard ``TransitionContext`` produced by the network solve.
    The public ``reset`` or ``reset_from_state`` runs before the scan, so custom
    initialization and host-side validation of explicit states are preserved.
    """
    episode_length = int(env.episode_length)
    if num_steps is None:
        num_steps = episode_length

    provider_split = "test" if env.data_split == "test" else "train"

    episode = jax.tree.map(
        lambda values: jnp.asarray(values, dtype=jnp.float32),
        env.episode_provider.get_episode_profiles(episode_index, split=provider_split),
    )

    def collect(
        rollout_key: jax.Array,
        state: Any,
        time_step: Any,
        episode_batch: Any,
    ) -> dict[str, Any]:
        def step(carry: tuple[Any, Any, jax.Array, jax.Array], next_time_index: Any):
            current_state, current_time_step, active, step_key = carry
            # In plain Python this is: if inactive, pass zero arrays to the
            # policy, still execute the fixed scan body, and retain old state.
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
            policy_state = jax.tree.map(
                lambda values: (
                    jnp.where(active, values, jnp.zeros_like(values))
                    if hasattr(values, "dtype")
                    else values
                ),
                current_state,
            )
            actions, step_key = action_function(
                policy_time_step,
                policy_state,
                step_key,
            )
            step_key, environment_key = jax.random.split(step_key)
            if include_grid_telemetry:
                candidate_state, candidate_time_step, telemetry = (
                    _step_with_distribution_telemetry(
                        env,
                        environment_key,
                        current_state,
                        env._flat_agent_actions(actions),
                        slice_episode_step(episode_batch, next_time_index),
                    )
                )
                candidate_time_step = env._agent_time_step(candidate_time_step)
            else:
                candidate_state, candidate_time_step, telemetry = (
                    env.step_with_telemetry(
                        environment_key,
                        current_state,
                        actions,
                        slice_episode_step(episode_batch, next_time_index),
                    )
                )
            next_state = jax.tree.map(
                lambda new, old: jnp.where(active, new, old),
                candidate_state,
                current_state,
            )
            next_time_step = jax.tree.map(
                lambda new, old: jnp.where(active, new, old),
                candidate_time_step,
                current_time_step,
            )
            next_active = active & ~(
                candidate_time_step.terminated | candidate_time_step.truncated
            )
            output = {
                "active": active,
                "actions": actions,
                "states": next_state,
                "time_steps": next_time_step,
                "telemetry": telemetry,
            }
            return (
                next_state,
                next_time_step,
                next_active,
                step_key,
            ), output

        _, trace = jax.lax.scan(
            step,
            (
                state,
                time_step,
                jnp.asarray(True, dtype=jnp.bool_),
                rollout_key,
            ),
            episode_next_time_indices(
                num_steps=num_steps,
                episode_length=episode_length,
            ),
        )
        return trace

    with nullcontext() if jit else jax.disable_jit():
        rollout_key, reset_key = jax.random.split(key)
        initial_step = slice_episode_step(episode, 0)
        if init_state_arrays is None:
            state, time_step = env.reset(reset_key, initial_step)
        else:
            state, time_step = env.reset_from_state(
                reset_key,
                initial_step,
                init_state_arrays,
            )
        raw_trace = jax.jit(collect)(rollout_key, state, time_step, episode)
    valid_steps = int(
        np.asarray(jax.device_get(raw_trace["active"]), dtype=np.int32).sum()
    )
    host_trace = _host_time_slice(raw_trace, valid_steps)
    return RolloutTrace(
        episode_index=episode_index,
        actions=host_trace["actions"],
        states=host_trace["states"],
        time_steps=host_trace["time_steps"],
        telemetry=host_trace["telemetry"],
    )


def collect_policy_rollout(
    env: Any,
    policy: Policy,
    *,
    evaluation_seed: int,
    episode_index: int,
    deterministic: bool,
    include_grid_telemetry: bool = False,
) -> RolloutTrace:
    """Reproduce one independent evaluator episode with full telemetry.

    Earlier test episodes are replayed before ``episode_index`` so policy state and
    the separate action/environment RNG streams match :func:`evaluate_policy`.
    Only the requested episode is transferred to the host.
    ``include_grid_telemetry`` retains bus voltages and line measurements from
    the same solve for grid animations; it does not change the transition.
    """
    return next(
        iter_policy_rollouts(
            env,
            policy,
            evaluation_seed=evaluation_seed,
            episode_indices=(episode_index,),
            deterministic=deterministic,
            include_grid_telemetry=include_grid_telemetry,
        )
    )


def iter_policy_records(
    env: Any,
    policy: Policy,
    *,
    evaluation_seed: int,
    episode_indices: Sequence[int],
    deterministic: bool,
    record_step: Any,
    initial_state_arrays: tuple[jax.Array, ...] | None = None,
    include_grid_telemetry: bool = False,
) -> Iterator[tuple[int, Any]]:
    """Replay independent test episodes and yield caller-selected host records.

    Replay stays chronological through the largest requested index. Each episode
    uses the evaluator's policy preparation/reset and separate action/environment
    keys. Unique requested traces move to the host in chronological order. The
    ``record_step`` has the same pure-JAX signature as ``scan_policy_episode``
    and returns a dictionary without an ``active`` key (added by this iterator).
    Reduce large device arrays there before the scan stores them. Returned
    records have a leading active-time axis. The iterator yields
    ``(episode_index, records)`` and retains no history. All preceding episodes
    still execute so nonzero-day PRNG and policy state match evaluation.
    ``initial_state_arrays`` fixes each day's physical reset, for example to
    ``env.initial_state_arrays(use_random_perturbation=False)``.
    Set ``include_grid_telemetry`` for full distribution/transmission arrays.
    """
    if env.data_split != "test":
        raise ValueError(
            "Policy rollout collection requires an evaluation environment."
        )
    requested_indices = tuple(episode_indices)

    if not requested_indices:
        return
    requested_index_set = set(requested_indices)

    def collect_episode(
        current_policy: Policy,
        reset_key: jax.Array,
        policy_state: Any,
        action_key: jax.Array,
        environment_key: jax.Array,
        episode: Any,
    ) -> tuple[Any, jax.Array, jax.Array, dict[str, Any]]:
        state, time_step = env.reset_env(
            reset_key, slice_episode_step(episode, 0), initial_state_arrays
        )

        final_carry, (valid, trace) = scan_policy_episode(
            env,
            current_policy,
            state,
            time_step,
            policy_state,
            action_key,
            environment_key,
            episode,
            deterministic=deterministic,
            record_step=record_step,
            include_grid_telemetry=include_grid_telemetry,
        )
        _, _, final_policy_state, action_key, environment_key, _ = final_carry
        return (
            final_policy_state,
            action_key,
            environment_key,
            dict(active=valid, **trace),
        )

    compiled_collect = jax.jit(collect_episode)
    base_key = jax.random.PRNGKey(evaluation_seed)
    environment_key = jax.random.fold_in(base_key, 0)
    action_key = jax.random.fold_in(base_key, 1)
    policy_state = policy.initial_state(())
    for current_episode_index in range(max(requested_indices) + 1):
        source_episode = env.episode_provider.get_episode(split="test", index=current_episode_index)
        metadata = source_episode.metadata
        episode = jax.tree.map(
            lambda values: jnp.asarray(values, dtype=jnp.float32),
            source_episode.profiles,
        )
        policy_state = policy.prepare_episode(
            policy_state,
            PolicyEpisodeContext(
                episode_index=jnp.asarray(current_episode_index, dtype=jnp.int32),
                source_block_id=jnp.asarray(metadata.source_block_id, dtype=jnp.int32),
            ),
        )
        policy_state = policy.reset(policy_state, jnp.asarray(True, dtype=jnp.bool_))
        environment_key, reset_key = jax.random.split(environment_key)
        policy_state, action_key, environment_key, trace = compiled_collect(
            policy,
            reset_key,
            policy_state,
            action_key,
            environment_key,
            episode,
        )
        if current_episode_index in requested_index_set:
            active = np.asarray(jax.device_get(trace["active"]), dtype=np.bool_)
            host_trace = _host_time_slice(trace, int(np.count_nonzero(active)))
            yield current_episode_index, host_trace
        del trace


def iter_policy_rollouts(
    env: Any,
    policy: Policy,
    *,
    evaluation_seed: int,
    episode_indices: Sequence[int],
    deterministic: bool,
    include_grid_telemetry: bool = False,
    initial_state_arrays: tuple[jax.Array, ...] | None = None,
) -> Iterator[RolloutTrace]:
    """Collect complete test traces with the evaluator's chronological keys."""
    observation_specs = env.observation_spec()
    action_specs = env.action_spec()
    observation_offsets = np.r_[
        0, np.cumsum([observation_specs[name].shape[0] for name in env.agents])
    ]
    action_offsets = np.r_[
        0, np.cumsum([action_specs[name].shape[0] for name in env.agents])
    ]

    def record_step(previous, candidate, candidate_step, actions, telemetry):
        return dict(actions=actions, states=candidate,
                    time_steps=candidate_step, telemetry=telemetry)

    for episode_index, host_trace in iter_policy_records(
        env, policy, evaluation_seed=evaluation_seed,
        episode_indices=episode_indices, deterministic=deterministic,
        record_step=record_step, initial_state_arrays=initial_state_arrays,
        include_grid_telemetry=include_grid_telemetry,
    ):
        arrays = host_trace["time_steps"]
        time_steps = TimeStep(
            observations={
                name: arrays.observations[
                    ..., observation_offsets[i] : observation_offsets[i + 1]
                ]
                for i, name in enumerate(env.agents)
            },
            rewards={
                name: arrays.rewards[..., i] for i, name in enumerate(env.agents)
            },
            global_observation=arrays.global_observation,
            first=arrays.first,
            terminated=arrays.terminated,
            truncated=arrays.truncated,
            discount=arrays.discount,
            costs=arrays.costs,
            constraints=arrays.constraints,
        )
        yield RolloutTrace(
            episode_index=episode_index,
            actions={
                name: host_trace["actions"][
                    ..., action_offsets[i] : action_offsets[i + 1]
                ]
                for i, name in enumerate(env.agents)
            },
            states=host_trace["states"],
            time_steps=time_steps,
            telemetry=host_trace["telemetry"],
        )
