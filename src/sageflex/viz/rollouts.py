"""Collect one standard telemetry trace and plot device-level rollouts."""

from __future__ import annotations

from sageflex.envs.tools import env_runtime, env_validation

from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import matplotlib
import matplotlib.pyplot as plt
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
) -> RolloutTrace:
    """Reproduce one independent evaluator episode with full telemetry.

    Earlier test episodes are replayed before ``episode_index`` so policy state and
    the separate action/environment RNG streams match :func:`evaluate_policy`.
    Only the requested episode is transferred to the host.
    """
    if env.data_split != "test":
        raise ValueError("collect_policy_rollout requires an evaluation environment.")
    if isinstance(evaluation_seed, bool) or not isinstance(evaluation_seed, int):
        raise TypeError("evaluation_seed must be an integer.")
    if not 0 <= evaluation_seed <= np.iinfo(np.uint32).max:
        raise ValueError("evaluation_seed must fit in uint32.")
    if isinstance(episode_index, bool) or not isinstance(episode_index, int):
        raise TypeError("episode_index must be an integer.")
    split_size = env.episode_provider.get_split_episode_count("test")
    if episode_index < 0 or episode_index >= split_size:
        raise IndexError(
            f"episode_index={episode_index} is outside 'test' split size {split_size}."
        )
    if type(deterministic) is not bool:
        raise TypeError("deterministic must be a Boolean.")
    requested_episode_index = episode_index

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
            candidate_state, candidate_time_step, telemetry = (
                env.step_with_telemetry(
                    step_key,
                    current_state,
                    actions,
                    slice_episode_step(episode, next_time_index),
                )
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
    requested_trace = None

    for current_episode_index in range(requested_episode_index + 1):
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
        if current_episode_index == requested_episode_index:
            requested_trace = trace

    assert requested_trace is not None
    active = np.asarray(
        jax.device_get(requested_trace["active"]), dtype=np.bool_
    )
    valid_steps = int(np.count_nonzero(active))
    host_trace = _host_time_slice(requested_trace, valid_steps)
    return RolloutTrace(
        episode_index=requested_episode_index,
        actions=host_trace["actions"],
        states=host_trace["states"],
        time_steps=host_trace["time_steps"],
        telemetry=host_trace["telemetry"],
    )


def _profile_history_by_owner(env, group_name, profile_history):
    """Aggregate exact ``(N_target, T)`` profile rows for host-side plotting."""
    history = np.asarray(profile_history, dtype=np.float32)
    if history.ndim != 2:
        raise ValueError(
            f"{group_name} profile history must have rank two, got {history.shape}."
        )
    if group_name not in env.episode_provider.profile_plan.group_names:
        if history.shape[0] != 0:
            raise ValueError(
                f"Absent profile group {group_name!r} has {history.shape[0]} rows."
            )
        return np.zeros((env.num_agents, history.shape[1]), dtype=np.float32)
    group = env.episode_provider.profile_plan.group(group_name)
    if history.shape[0] != len(group.requirement.targets):
        raise ValueError(
            f"{group_name} profile history has {history.shape[0]} rows; expected "
            f"{len(group.requirement.targets)}."
        )
    by_owner = np.zeros((env.num_agents, history.shape[1]), dtype=np.float32)
    np.add.at(by_owner, group.owner_indices, history)
    return by_owner


def _plot_device_state(
    ax: Any, env: Any, telemetry: dict[str, np.ndarray], device_index: int,
    timesteps: np.ndarray,
) -> None:
    """Draw stored energy or temperature with the device's physical limits."""
    device_type = env.device_types_list[device_index]
    T = len(timesteps)
    if device_type == "battery":
        soc_hist = np.asarray(telemetry["soc_kWh"], dtype=np.float32).T
        ax.step(timesteps, soc_hist[device_index, :T], where="post", label="SoC")
        capacity = float(env.capacity_list[device_index])
        ax.axhline(capacity, color="r", linestyle="--", label="Max SoC")
        ax.axhline(0.0, color="g", linestyle="--", label="Min SoC")
        if device_index == 0:
            ax.set_ylabel("SoC (kWh)")
    elif device_type == "heat_pump":
        indoor_temp_hist = np.asarray(
            telemetry["indoor_temp_degC"], dtype=np.float32
        ).T
        ax.step(timesteps, indoor_temp_hist[device_index, :T], where="post", label="Indoor Temp")
        setpoint = float(env.hp_setpoint_list[device_index])
        deadband = float(env.hp_deadband_list[device_index])
        ax.axhline(setpoint, color="r", linestyle="--", label="Setpoint")
        ax.axhline(setpoint + deadband, color="gray", linestyle="--", label="Upper Band")
        ax.axhline(setpoint - deadband, color="gray", linestyle="--", label="Lower Band")
        if device_index == 0:
            ax.set_ylabel("Indoor Temp (degC)")
    else:
        ax.text(
            0.5,
            0.5,
            "NA",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=16,
            color="gray",
        )
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    if device_type != "gen":
        ax.grid(True)


def _plot_device_action(
    ax: Any, env: Any, device_index: int, timesteps: np.ndarray,
    power_hist: np.ndarray,
) -> None:
    """Draw realised device power and its model-specific action limits."""
    device_type = env.device_types_list[device_index]
    T = len(timesteps)
    if device_type == "battery":
        power_limit = float(env.max_power_list[device_index])
        minimum_power = -power_limit
        maximum_power = power_limit
    elif device_type == "heat_pump":
        maximum_power = float(env.max_power_list[device_index])
        minimum_power = 0.0
    elif device_type == "gen":
        generator = env.all_device_instances[device_index]
        minimum_power = float(jnp.asarray(generator.p_min).reshape(-1)[0])
        maximum_power = float(jnp.asarray(generator.p_max).reshape(-1)[0])
    else:
        minimum_power = None
        maximum_power = None
    if minimum_power is not None and maximum_power is not None:
        ax.axhline(
            maximum_power,
            color="r",
            linestyle="--",
            label="Max Power",
        )
        ax.axhline(
            minimum_power,
            color="g",
            linestyle="--",
            label="Min Power",
        )
        ax.step(
            timesteps,
            power_hist[device_index, :T],
            where="post",
            label="Actual Power",
            zorder=3,
        )
    elif env.device_specs_by_type[device_type].controllable:
        ax.step(
            timesteps,
            power_hist[device_index, :T],
            where="post",
            label="Actual Power",
            zorder=3,
        )
        ax.legend()
    else:
        ax.text(
            0.5,
            0.5,
            "Non-controllable device",
            transform=ax.transAxes,
            ha="center",
            va="center",
            color="gray",
        )
    if device_index == 0:
        ax.set_ylabel("Power (kW)")
    ax.grid(True)


def plot_rollout(
    env: Any,
    rollout: RolloutTrace,
    *,
    save_path: str | Path | None = None,
) -> None:
    """Plot devices and network summaries, retaining each feeder's voltage limits."""
    telemetry = rollout.telemetry
    network_converged = np.asarray(
        telemetry["network_solver_converged"], dtype=bool,
    )
    distribution_converged = np.asarray(
        telemetry.get("distribution_power_flow_converged", network_converged),
        dtype=bool,
    )
    # Telemetry is time-major ``(T, axis...)``; plotting uses ``(axis, T)``.
    power_hist = np.asarray(
        telemetry["device_action_power_kW"], dtype=np.float32
    ).T
    import_price_hist = np.asarray(
        telemetry["import_price_GBP_per_kWh"], dtype=np.float32
    ).T
    export_price_hist = np.asarray(
        telemetry["export_price_GBP_per_kWh"], dtype=np.float32
    ).T
    substation_power_hist = np.where(
        network_converged,
        np.asarray(telemetry["substation_power_kW"], dtype=np.float32),
        np.nan,
    )
    # Failed iterates remain in telemetry for diagnosis, not in operating curves.
    (
        v_min_A_hist, v_max_A_hist,
        v_min_B_hist, v_max_B_hist,
        v_min_C_hist, v_max_C_hist,
    ) = (
        np.where(
            distribution_converged,
            np.asarray(telemetry[name], dtype=np.float32),
            np.nan,
        )
        for name in (
            "v_min_A_pu", "v_max_A_pu", "v_min_B_pu",
            "v_max_B_pu", "v_min_C_pu", "v_max_C_pu",
        )
    )
    transmission_voltage_min_hist = telemetry.get(
        "transmission_constraint_voltage_min_pu"
    )
    transmission_voltage_max_hist = telemetry.get(
        "transmission_constraint_voltage_max_pu"
    )
    transmission_lineflow_actual_mva_hist = telemetry.get(
        "transmission_lineflow_actual_MVA"
    )
    transmission_voltage_vio_hist = (
        rollout.time_steps.constraints.raw_global_violations.get(
            "transmission_voltage_pu"
        )
    )
    timesteps = np.arange(power_hist.shape[-1])
    T = len(timesteps)
    device_count = int(env.num_devices)
    demand_by_owner = (
        _profile_history_by_owner(
            env, "demand", np.asarray(telemetry["demand_kW"], dtype=np.float32).T,
        )
        if env.device_type_counts.get("demand", 0)
        else np.zeros((env.num_agents, T), dtype=np.float32)
    )
    solar_by_owner = (
        _profile_history_by_owner(
            env, "solar", np.asarray(telemetry["solar_kW"], dtype=np.float32).T,
        )
        if env.device_type_counts.get("solar", 0)
        else np.zeros((env.num_agents, T), dtype=np.float32)
    )
    network = env.network
    has_substation_panel = "substation" in env.global_constraint_names
    if has_substation_panel and (
        not hasattr(network, "substation_import_limit_kW")
        or not hasattr(network, "substation_export_limit_kW")
    ):
        raise TypeError(
            "The 'substation' task contract requires network import/export "
            "capacity attributes."
        )
    if isinstance(network, TransmissionDistributionNetwork):
        distribution_network = (
            network.distributions[0] if len(network.distributions) == 1 else None
        )
    elif isinstance(network, DistributionNetwork):
        distribution_network = network
    else:
        distribution_network = None
    has_transmission_panel = (
        transmission_voltage_min_hist is not None
        and transmission_voltage_max_hist is not None
        and transmission_lineflow_actual_mva_hist is not None
    )
    if distribution_network is None:
        network_v_min = np.nan
        network_v_max = np.nan
    else:
        network_v_min = float(distribution_network.feeder.v_min)
        network_v_max = float(distribution_network.feeder.v_max)

    matplotlib.rcParams.update({"font.size": 13})

    network_rows = 2 if has_transmission_panel else 1
    network_columns = 1 if has_substation_panel else 3
    if has_transmission_panel:
        network_columns = 4
    fig = plt.figure(figsize=(
        4.0 * max(device_count, network_columns),
        13 + 2.6 * (network_rows - 1),
    ))
    gs = fig.add_gridspec(
        4 + network_rows,
        device_count,
        height_ratios=[1, 1, 1, 1] + [1.2] * network_rows,
    )
    axes = np.empty((4, device_count), dtype=object)

    for row_index in range(4):
        for device_index in range(device_count):
            axes[row_index, device_index] = fig.add_subplot(gs[row_index, device_index])

    for device_index in range(device_count):
        device_title = env.device_display_names[device_index]
        owner_index = int(env.device_to_agent[device_index])

        ax = axes[0, device_index]
        ax.plot(
            timesteps,
            import_price_hist[owner_index, :T],
            label="Import Price",
        )
        ax.plot(
            timesteps,
            export_price_hist[owner_index, :T],
            label="Export Price",
        )
        ax.set_title(device_title)
        if device_index == 0:
            ax.set_ylabel("Price (£/kWh)")
            ax.legend()
        ax.grid(True)

        ax = axes[1, device_index]
        ax.plot(timesteps, solar_by_owner[owner_index, :T], label="Solar")
        ax.plot(timesteps, demand_by_owner[owner_index, :T], label="Demand")
        if device_index == 0:
            ax.set_ylabel("Power (kW)")
            ax.legend()
        ax.grid(True)

        _plot_device_state(
            axes[2, device_index], env, telemetry, device_index, timesteps,
        )
        _plot_device_action(
            axes[3, device_index], env, device_index, timesteps, power_hist,
        )

    for agent_index, device_indices in enumerate(env.agent_device_indices):
        left_ax = axes[0, int(device_indices[0])]
        right_ax = axes[0, int(device_indices[-1])]
        left = left_ax.get_position().x0
        right = right_ax.get_position().x1
        center = 0.5 * (left + right)
        fig.text(
            center,
            0.985,
            env.agents[agent_index],
            ha="center",
            va="top",
            fontsize=17,
            fontweight="bold",
        )

    if has_substation_panel:
        ax_sub = fig.add_subplot(gs[4, :])
        ax_sub.step(timesteps, substation_power_hist[:T], where="post",
                    color="steelblue", label="Substation Power")
        import_limit = float(network.substation_import_limit_kW)
        export_limit = float(network.substation_export_limit_kW)
        ax_sub.axhline(
            import_limit,
            color="r",
            linestyle="--",
            label=f"Max Import ({import_limit:.1f} kW)",
        )
        ax_sub.axhline(
            -export_limit,
            color="g",
            linestyle="--",
            label=f"Max Export ({export_limit:.1f} kW)",
        )
        ax_sub.axhline(0, color="gray", linestyle=":", linewidth=0.8)
        ax_sub.set_ylabel("Substation Power (kW)")
        ax_sub.set_xlabel("Time step")
        ax_sub.legend(loc="upper right")
        ax_sub.grid(True)
    elif isinstance(network, TransmissionDistributionNetwork) and len(network.distributions) > 1:
        # A population-wide envelope cannot identify which feeder's limits apply.
        voltage_gs = gs[4, :].subgridspec(1, len(network.distributions))
        for index, (name, distribution) in enumerate(zip(
            network.feeder_names, network.distributions, strict=True,
        )):
            ax_voltage = fig.add_subplot(voltage_gs[0, index])
            converged = np.asarray(telemetry["feeder_converged"])[:T, index]
            minimum = np.where(
                converged, np.asarray(telemetry["feeder_voltage_min_pu"])[:T, index], np.nan,
            )
            maximum = np.where(
                converged, np.asarray(telemetry["feeder_voltage_max_pu"])[:T, index], np.nan,
            )
            ax_voltage.fill_between(timesteps, minimum, maximum, color="blue", alpha=0.2)
            marker = "o" if np.count_nonzero(converged) == 1 else None
            ax_voltage.plot(timesteps, minimum, marker=marker, color="blue", label="minimum")
            ax_voltage.plot(timesteps, maximum, marker=marker, color="blue", linestyle=":", label="maximum")
            ax_voltage.axhline(distribution.feeder.v_min, color="r", linestyle="--", label="lower limit")
            ax_voltage.axhline(distribution.feeder.v_max, color="r", linestyle="--", label="upper limit")
            ax_voltage.set_title(f"{name} voltage (all phases)")
            ax_voltage.set_ylabel("Voltage (pu)")
            ax_voltage.set_xlabel("Time step")
            ax_voltage.legend(loc="best")
            ax_voltage.grid(True)
    else:
        voltage_gs = gs[4, :].subgridspec(1, 3, wspace=0.5)
        ax_volt_a = fig.add_subplot(voltage_gs[0, 0])
        ax_volt_b = fig.add_subplot(voltage_gs[0, 1])
        ax_volt_c = fig.add_subplot(voltage_gs[0, 2])

        ax_volt_a.fill_between(
            timesteps,
            v_min_A_hist[:T],
            v_max_A_hist[:T],
            color="blue",
            alpha=0.3,
            label="Voltage Range",
        )
        ax_volt_a.axhline(network_v_min, color="r", linestyle="--")
        ax_volt_a.axhline(network_v_max, color="r", linestyle="--")
        ax_volt_a.set_ylabel("Phase A (pu)")
        ax_volt_a.set_xlabel("Time step")
        ax_volt_a.grid(True)

        ax_volt_b.fill_between(
            timesteps,
            v_min_B_hist[:T],
            v_max_B_hist[:T],
            color="green",
            alpha=0.3,
            label="Voltage Range",
        )
        ax_volt_b.axhline(network_v_min, color="r", linestyle="--")
        ax_volt_b.axhline(network_v_max, color="r", linestyle="--")
        ax_volt_b.set_ylabel("Phase B (pu)")
        ax_volt_b.set_xlabel("Time step")
        ax_volt_b.grid(True)

        ax_volt_c.fill_between(
            timesteps,
            v_min_C_hist[:T],
            v_max_C_hist[:T],
            color="orange",
            alpha=0.3,
            label="Voltage Range",
        )
        ax_volt_c.axhline(network_v_min, color="r", linestyle="--")
        ax_volt_c.axhline(network_v_max, color="r", linestyle="--")
        ax_volt_c.set_ylabel("Phase C (pu)")
        ax_volt_c.set_xlabel("Time step")
        ax_volt_c.grid(True)
        if T == 1 or np.count_nonzero(distribution_converged) == 1:
            # A lone valid sample has zero area, including before a failed solve.
            sample_index = int(np.argmax(distribution_converged))
            for axis, minimum, maximum, color in (
                (ax_volt_a, v_min_A_hist, v_max_A_hist, "blue"),
                (ax_volt_b, v_min_B_hist, v_max_B_hist, "green"),
                (ax_volt_c, v_min_C_hist, v_max_C_hist, "orange"),
            ):
                axis.plot(
                    [timesteps[sample_index]] * 2,
                    [minimum[sample_index], maximum[sample_index]], "o-", color=color,
                )

    if has_transmission_panel:
        transmission_gs = gs[5, :].subgridspec(1, 4, wspace=0.5)
        ax_trans_v = fig.add_subplot(transmission_gs[0, 0])
        ax_trans_flow = fig.add_subplot(transmission_gs[0, 1])
        ax_trans_vio = fig.add_subplot(transmission_gs[0, 2])
        ax_trans_flow_vio = fig.add_subplot(transmission_gs[0, 3])

        if not isinstance(network, TransmissionDistributionNetwork):
            raise TypeError(
                "Transmission histories require a "
                "TransmissionDistributionNetwork."
            )
        transmission_converged = np.asarray(
            telemetry["transmission_solver_converged"], dtype=bool,
        )
        transmission_voltage_min_hist = np.where(
            transmission_converged, transmission_voltage_min_hist, np.nan,
        )
        transmission_voltage_max_hist = np.where(
            transmission_converged, transmission_voltage_max_hist, np.nan,
        )
        transmission_voltage_vio_hist = np.where(
            transmission_converged, transmission_voltage_vio_hist, np.nan,
        )
        trans_v_min_limit = float(network.transmission.v_min)
        trans_v_max_limit = float(network.transmission.v_max)
        if network.transmission.line_constraint == "current":
            line_actual = np.asarray(telemetry["transmission_line_loading"])[:T].max(axis=(1, 2))
            line_limit = 1.0
            line_unit = "I / I_limit"
            line_name = "Current loading"
        else:
            line_actual = transmission_lineflow_actual_mva_hist[:T]
            line_limit = float(network.transmission.line_mva_limit)
            line_unit = "MVA"
            line_name = "Lineflow"
        line_actual = np.where(transmission_converged, line_actual, np.nan)
        transmission_lineflow_vio = np.where(
            transmission_converged,
            np.maximum(line_actual - line_limit, 0.0) if line_limit > 0 else 0.0,
            np.nan,
        )

        ax_trans_v.fill_between(
            timesteps,
            transmission_voltage_min_hist[:T],
            transmission_voltage_max_hist[:T],
            color="purple",
            alpha=0.25,
            label="Voltage range",
        )
        if T == 1 or np.count_nonzero(transmission_converged) == 1:
            sample_index = int(np.argmax(transmission_converged))
            ax_trans_v.plot(
                [timesteps[sample_index]] * 2,
                [transmission_voltage_min_hist[sample_index], transmission_voltage_max_hist[sample_index]],
                "o-", color="purple",
            )
        ax_trans_v.axhline(trans_v_min_limit, color="r", linestyle="--")
        ax_trans_v.axhline(trans_v_max_limit, color="r", linestyle="--")
        ax_trans_v.set_title("Transmission PQ Voltage Constraint")
        ax_trans_v.set_ylabel("PQ bus V (pu)")
        ax_trans_v.set_xlabel("Time step")
        ax_trans_v.legend(loc="best")
        ax_trans_v.grid(True)

        ax_trans_flow.step(
            timesteps,
            line_actual,
            where="post",
            color="teal",
            label=f"Max {line_name.lower()}",
        )
        if line_limit > 0:
            ax_trans_flow.axhline(
                line_limit,
                color="r",
                linestyle="--",
                label=f"Limit ({line_limit:.1f} {line_unit})",
            )
        ax_trans_flow.set_title(f"Transmission {line_name} Constraint")
        ax_trans_flow.set_ylabel(line_unit)
        ax_trans_flow.set_xlabel("Time step")
        ax_trans_flow.legend(loc="best")
        ax_trans_flow.grid(True)

        ax_trans_vio.step(
            timesteps,
            transmission_voltage_vio_hist[:T],
            where="post",
            color="purple",
            label="Voltage violation (pu)",
        )
        ax_trans_vio.set_title("Voltage Violation")
        ax_trans_vio.set_ylabel("Violation (pu)")
        ax_trans_vio.set_xlabel("Time step")
        ax_trans_vio.legend(loc="best")
        ax_trans_vio.grid(True)

        ax_trans_flow_vio.step(
            timesteps,
            transmission_lineflow_vio,
            where="post",
            color="teal",
            label=f"{line_name} violation ({line_unit})",
        )
        ax_trans_flow_vio.set_title(f"{line_name} Violation")
        ax_trans_flow_vio.set_ylabel(f"Violation ({line_unit})")
        ax_trans_flow_vio.set_xlabel("Time step")
        ax_trans_flow_vio.legend(loc="best")
        ax_trans_flow_vio.grid(True)

    for axis in fig.axes:
        for line in axis.lines:
            if len(line.get_xdata()) == 1 or np.count_nonzero(np.isfinite(line.get_ydata())) == 1:
                line.set_marker("o")

    failed_steps = int(np.count_nonzero(~network_converged))
    if failed_steps:
        fig.text(
            0.5, 0.01,
            f"Power flow did not converge ({failed_steps} step(s)).\n"
            "Failed network values omitted.",
            ha="center", va="bottom", color="#b91c1c", fontsize=11,
        )
    plt.tight_layout(rect=(0, 0.05 if failed_steps else 0, 1, 0.965))
    if save_path is not None:
        output_path = Path(save_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path)
        print(f"\nGrouped rollout plot saved to {output_path}")
    plt.show()
