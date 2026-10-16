"""Collect transition-consistent telemetry for rollout visualizations."""

from __future__ import annotations

from sageflex.envs.tools import env_runtime, env_validation

from collections.abc import Iterator, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from sageflex.algorithms.api import Policy, PolicyEpisodeContext
from sageflex.algorithms.tools.rollout import (
    episode_next_time_indices,
    slice_episode_step,
)
from sageflex.envs.tools.transition import TransitionContext
from sageflex.envs.networks.distribution import (
    DistributionNetwork,
    DistributionMeasurements,
)
from sageflex.envs.networks.transmission_distribution import (
    TransmissionDistributionNetwork,
    TransmissionDistributionMeasurements,
)

from .rollout_plots import plot_rollout as plot_rollout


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


def _distribution_measurements(transition: Any) -> DistributionMeasurements:
    context = transition.telemetry_context
    if not isinstance(context, TransitionContext):
        raise TypeError(
            "Distribution visualization requires the standard transition "
            "context so it can record the original network measurements."
        )
    measurements = context.network_step.measurements
    if isinstance(measurements, TransmissionDistributionMeasurements):
        measurements = measurements.distribution
    if not isinstance(measurements, DistributionMeasurements):
        raise TypeError(
            "Distribution visualization requires DistributionMeasurements."
        )
    return measurements


def _require_distribution_network(env: Any) -> None:
    """Reject grid-detail requests for environments without a feeder solve."""
    network = env.network
    if isinstance(
        network,
        (DistributionNetwork, TransmissionDistributionNetwork),
    ):
        return
    raise TypeError(
        "include_grid_telemetry=True requires a distribution or "
        "transmission-distribution network block."
    )


def _step_with_distribution_telemetry(
    env: Any,
    key: jax.Array,
    state: Any,
    actions: dict[str, jax.Array],
    next_episode_step: Any,
) -> tuple[Any, Any, dict[str, jax.Array]]:
    """Step once and append full feeder arrays from that same network solve."""
    transition = env.step_env(key, state, actions, next_episode_step)
    transition = env_runtime.finalize_transition(env, state, transition)
    telemetry = env.telemetry(transition)
    env_validation.validate_telemetry(env, telemetry)
    measurements = _distribution_measurements(transition)
    telemetry = {
        **telemetry,
        "distribution_bus_voltage_pu": measurements.bus_voltage_pu,
        "distribution_line_current_A": measurements.line_current_A,
        "distribution_meter_voltage_pu": measurements.meter_voltage_pu,
    }
    network_measurements = transition.telemetry_context.network_step.measurements
    if isinstance(network_measurements, TransmissionDistributionMeasurements):
        transmission = network_measurements.transmission
        telemetry["transmission_bus_voltage_pu"] = transmission.bus_voltage_pu
        telemetry["transmission_line_flow_MVA"] = transmission.line_flow_MVA
        if transmission.line_current_A is not None:
            telemetry["transmission_line_current_A"] = transmission.line_current_A
    return (
        transition.next_state,
        env_runtime.time_step_from_transition(env, state, transition),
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
    distribution bus and line arrays for :mod:`sageflex.viz.grid`; it requires
    the standard ``TransitionContext`` produced by the network solve.
    The public ``reset`` or ``reset_from_state`` runs before the scan, so custom
    initialization and host-side validation of explicit states are preserved.
    """
    episode_length = int(env.episode_length)
    if num_steps is None:
        num_steps = episode_length
    if isinstance(num_steps, bool) or not isinstance(num_steps, int):
        raise TypeError("num_steps must be an integer.")
    if num_steps < 1 or num_steps > episode_length:
        raise ValueError(f"num_steps must be between 1 and {episode_length}.")
    if type(jit) is not bool:
        raise TypeError("jit must be a Boolean.")
    if type(include_grid_telemetry) is not bool:
        raise TypeError("include_grid_telemetry must be a Boolean.")
    if isinstance(episode_index, bool) or not isinstance(episode_index, int):
        raise TypeError("episode_index must be an integer.")

    provider_split = "test" if env.data_split == "test" else "train"
    split_size = env.episode_provider.get_split_episode_count(provider_split)
    if episode_index < 0 or episode_index >= split_size:
        raise IndexError(
            f"episode_index={episode_index} is outside {provider_split!r} split size "
            f"{split_size}."
        )
    episode = jax.tree.map(
        lambda values: jnp.asarray(values, dtype=jnp.float32),
        env.episode_provider.get_episode_profiles(
            episode_index, split=provider_split
        ),
    )
    if include_grid_telemetry:
        _require_distribution_network(env)

    def collect(
        rollout_key: jax.Array, state: Any, time_step: Any, episode_batch: Any,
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
                        actions,
                        slice_episode_step(episode_batch, next_time_index),
                    )
                )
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
                reset_key, initial_step, init_state_arrays,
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
    return next(iter_policy_rollouts(
        env,
        policy,
        evaluation_seed=evaluation_seed,
        episode_indices=(episode_index,),
        deterministic=deterministic,
        include_grid_telemetry=include_grid_telemetry,
    ))


def iter_policy_rollouts(
    env: Any,
    policy: Policy,
    *,
    evaluation_seed: int,
    episode_indices: Sequence[int],
    deterministic: bool,
    include_grid_telemetry: bool = False,
) -> Iterator[RolloutTrace]:
    """Replay independent test episodes once and yield each requested trace.

    Replay stays chronological through the largest requested index. Each episode
    uses the evaluator's policy preparation/reset and separate action/environment
    keys. Unique requested traces move to the host in chronological order. The
    iterator retains no trace history; an empty request yields no traces.
    Set ``include_grid_telemetry`` for full distribution/transmission arrays.
    """
    if env.data_split != "test":
        raise ValueError("Policy rollout collection requires an evaluation environment.")
    if include_grid_telemetry:
        _require_distribution_network(env)
    if isinstance(evaluation_seed, bool) or not isinstance(evaluation_seed, int):
        raise TypeError("evaluation_seed must be an integer.")
    if not 0 <= evaluation_seed <= np.iinfo(np.uint32).max:
        raise ValueError("evaluation_seed must fit in uint32.")
    requested_indices = tuple(episode_indices)
    split_size = env.episode_provider.get_split_episode_count("test")
    for episode_index in requested_indices:
        if isinstance(episode_index, bool) or not isinstance(episode_index, int):
            raise TypeError("episode_index must be an integer.")
        if episode_index < 0 or episode_index >= split_size:
            raise IndexError(
                f"episode_index={episode_index} is outside 'test' split size {split_size}."
            )
    if type(deterministic) is not bool:
        raise TypeError("deterministic must be a Boolean.")
    if not requested_indices:
        return
    requested_index_set = set(requested_indices)

    def collect_episode(
        current_policy: Policy,
        state: Any,
        time_step: Any,
        policy_state: Any,
        action_key: jax.Array,
        environment_key: jax.Array,
        episode: Any,
    ) -> tuple[Any, jax.Array, jax.Array, dict[str, Any]]:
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
            actions, candidate_policy_state, _ = current_policy.act(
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
            if include_grid_telemetry:
                candidate_state, candidate_time_step, telemetry = _step_with_distribution_telemetry(
                    env, step_key, current_state, actions,
                    slice_episode_step(episode, next_time_index),
                )
            else:
                candidate_state, candidate_time_step, telemetry = env.step_with_telemetry(
                    step_key,
                    current_state,
                    actions,
                    slice_episode_step(episode, next_time_index),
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
            done = candidate_time_step.terminated | candidate_time_step.truncated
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
                next_policy_state,
                next_action_key,
                next_environment_key,
                active & ~done,
            ), output

        final_carry, trace = jax.lax.scan(
            step,
            (
                state,
                time_step,
                policy_state,
                action_key,
                environment_key,
                jnp.asarray(True, dtype=jnp.bool_),
            ),
            episode_next_time_indices(
                num_steps=env.episode_length,
                episode_length=env.episode_length,
            ),
        )
        _, _, final_policy_state, action_key, environment_key, _ = final_carry
        return final_policy_state, action_key, environment_key, trace

    compiled_collect = jax.jit(collect_episode)
    base_key = jax.random.PRNGKey(evaluation_seed)
    environment_key = jax.random.fold_in(base_key, 0)
    action_key = jax.random.fold_in(base_key, 1)
    policy_state = policy.initial_state(())
    for current_episode_index in range(max(requested_indices) + 1):
        metadata = env.episode_provider.get_episode_metadata(
            current_episode_index, split="test"
        )
        episode = jax.tree.map(
            lambda values: jnp.asarray(values, dtype=jnp.float32),
            env.episode_provider.get_episode_profiles(
                current_episode_index, split="test"
            ),
        )
        policy_state = policy.prepare_episode(
            policy_state,
            PolicyEpisodeContext(
                episode_index=jnp.asarray(current_episode_index, dtype=jnp.int32),
                source_block_id=jnp.asarray(
                    metadata.source_block_id, dtype=jnp.int32
                ),
            ),
        )
        policy_state = policy.reset(
            policy_state, jnp.asarray(True, dtype=jnp.bool_)
        )
        environment_key, reset_key = jax.random.split(environment_key)
        state, time_step = env.reset(
            reset_key,
            slice_episode_step(episode, 0),
        )
        policy_state, action_key, environment_key, trace = compiled_collect(
            policy,
            state,
            time_step,
            policy_state,
            action_key,
            environment_key,
            episode,
        )
        if current_episode_index in requested_index_set:
            active = np.asarray(jax.device_get(trace["active"]), dtype=np.bool_)
            host_trace = _host_time_slice(trace, int(np.count_nonzero(active)))
            yield RolloutTrace(
                episode_index=current_episode_index,
                actions=host_trace["actions"],
                states=host_trace["states"],
                time_steps=host_trace["time_steps"],
                telemetry=host_trace["telemetry"],
            )
            del host_trace
        del trace
