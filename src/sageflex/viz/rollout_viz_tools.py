from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from sageflex.algorithms.util import episode_next_time_indices, slice_episode_step
from sageflex.envs.networks.distribution import DistributionBackend
from sageflex.envs.networks.transmission_distribution import (
    TransmissionDistributionBackend,
)


def _stack_debug_leaves(*values):
    return np.stack(
        [np.asarray(jax.device_get(value)) for value in values],
        axis=0,
    )


def _stack_debug_history(history):
    """Stack matching step PyTrees with a leading time axis."""
    return jax.tree.map(_stack_debug_leaves, *history)


def collect_debug_rollout(
    env,
    action_fn,
    key,
    *,
    data_idx=0,
    num_steps=4,
):
    """Run a short eager rollout and retain every public transition output.

    ``action_fn(time_step, state, key)`` returns ``(actions, next_key)``. The
    result stores each typed ``TimeStep`` directly and stops at an episode
    boundary. This eager helper is intended for inspecting custom research
    logic; use :func:`collect_rollout` for a compiled full-episode plot rollout.
    """
    if isinstance(num_steps, bool) or not isinstance(num_steps, int):
        raise TypeError("num_steps must be an integer.")
    if num_steps < 1 or num_steps > int(env.episode_length):
        raise ValueError(
            f"num_steps must be between 1 and {int(env.episode_length)}."
        )
    if isinstance(data_idx, bool) or not isinstance(data_idx, int):
        raise TypeError("data_idx must be an integer.")

    split = "test" if env.mode == "test" else "train"
    split_size = env.episode_provider.get_split_episode_count(split)
    if data_idx < 0 or data_idx >= split_size:
        raise IndexError(
            f"data_idx={data_idx} is outside {split!r} split size {split_size}."
        )
    episode = jax.tree.map(
        lambda values: jnp.asarray(values, dtype=jnp.float32),
        env.episode_provider.get_episode(data_idx, split=split),
    )

    histories = {
        "actions": [],
        "states": [],
        "time_steps": [],
        "telemetry": [],
    }
    key, reset_key = jax.random.split(key)
    next_time_indices = episode_next_time_indices(
        num_steps=num_steps,
        episode_length=int(env.episode_length),
    ).tolist()
    with jax.disable_jit():
        state, time_step = env.reset(
            reset_key,
            slice_episode_step(episode, 0),
        )
        for next_time_index in next_time_indices:
            actions, key = action_fn(time_step, state, key)
            key, step_key = jax.random.split(key)
            state, time_step, telemetry = env.step_with_telemetry(
                step_key,
                state,
                actions,
                slice_episode_step(episode, next_time_index),
            )
            histories["actions"].append(actions)
            histories["states"].append(state)
            histories["time_steps"].append(time_step)
            histories["telemetry"].append(telemetry)
            if bool(time_step.terminated | time_step.truncated):
                break

    return {
        name: _stack_debug_history(history)
        for name, history in histories.items()
    }


def collect_rollout(
    env,
    action_fn,
    key,
    data_idx=0,
    init_state_arrays: tuple[jnp.ndarray, ...] | None = None,
):
    """
    Collect one deterministic rollout for plotting.

    Args:
      env: environment with the SAGEflex State + TimeStep protocol.
      action_fn: callable(time_step, state, key) -> (actions_dict, next_key).
      key: PRNG key.
      data_idx: dataset day index for reset.
    """
    num_agents = int(env.num_agents)
    num_devices = int(env.num_devices)
    telemetry_names = {
        field.name for field in env.env_logic.telemetry_schema(env)
    }
    has_transmission_rollout = "transmission_lineflow_actual_MVA" in telemetry_names
    episode_length = int(env.episode_length)
    provider_split = "test" if env.mode == "test" else "train"
    split_size = env.episode_provider.get_split_episode_count(provider_split)
    if isinstance(data_idx, bool) or not isinstance(data_idx, int):
        raise TypeError("data_idx must be an integer.")
    if data_idx < 0 or data_idx >= split_size:
        raise IndexError(
            f"data_idx={data_idx} is outside {provider_split!r} split size "
            f"{split_size}."
        )
    episode_data = jax.tree.map(
        lambda values: jnp.asarray(values, dtype=jnp.float32),
        env.episode_provider.get_episode(data_idx, split=provider_split),
    )
    if init_state_arrays is not None:
        init_state_arrays = env._validate_initial_state_arrays(
            init_state_arrays
        )

    def _collect_rollout(rollout_key, episode):
        rollout_key, reset_key = jax.random.split(rollout_key)
        initial_step = slice_episode_step(episode, 0)
        state, time_step = env._reset_impl(
            reset_key,
            episode_step=initial_step,
            init_state_arrays=init_state_arrays,
        )

        def _step(step_carry, next_time_index):
            curr_state, curr_time_step, active, step_key = step_carry
            # Keep terminal state/TimeStep for diagnostics, but never feed
            # their potentially non-finite arrays to an inactive policy.
            policy_time_step = curr_time_step.replace(
                observations=jax.tree.map(
                    lambda values: jnp.where(
                        active, values, jnp.zeros_like(values)
                    ),
                    curr_time_step.observations,
                ),
                global_observation=jnp.where(
                    active,
                    curr_time_step.global_observation,
                    jnp.zeros_like(curr_time_step.global_observation),
                ),
            )
            policy_state = jax.tree.map(
                lambda values: (
                    jnp.where(active, values, jnp.zeros_like(values))
                    if hasattr(values, "dtype")
                    else values
                ),
                curr_state,
            )
            actions_dict, step_key = action_fn(
                policy_time_step,
                policy_state,
                step_key,
            )

            step_key, env_step_key = jax.random.split(step_key)
            next_episode_step = slice_episode_step(
                episode,
                next_time_index,
            )
            candidate_state, candidate_step, telemetry = env.step_with_telemetry(
                env_step_key,
                curr_state,
                actions_dict,
                next_episode_step,
            )
            next_state = jax.tree.map(
                lambda new, old: jnp.where(active, new, old),
                candidate_state,
                curr_state,
            )
            next_time_step = jax.tree.map(
                lambda new, old: jnp.where(active, new, old),
                candidate_step,
                curr_time_step,
            )
            power_hist = jnp.where(
                active,
                telemetry["device_action_power_kW"],
                jnp.zeros_like(telemetry["device_action_power_kW"]),
            )
            logical_power_hist = jnp.where(
                active,
                telemetry["agent_action_power_kW"],
                jnp.zeros_like(telemetry["agent_action_power_kW"]),
            )
            device_net_load_hist = jnp.where(
                active,
                telemetry["device_net_load_kW"],
                jnp.zeros_like(telemetry["device_net_load_kW"]),
            )

            step_out = {
                "valid": active,
                "soc_hist": jnp.asarray(next_state.soc, dtype=jnp.float32),
                "indoor_temp_hist": jnp.asarray(
                    next_state.indoor_temp,
                    dtype=jnp.float32,
                ),
                "gen_p_hist": jnp.asarray(next_state.gen_p_prev, dtype=jnp.float32),
                "power_hist": power_hist.reshape((num_devices,)),
                "device_net_load_hist": device_net_load_hist.reshape(
                    (num_devices,)
                ),
                "logical_power_hist": logical_power_hist.reshape((num_agents,)),
                "solar_hist": jnp.asarray(
                    telemetry["solar_kW"], dtype=jnp.float32
                ),
                "demand_hist": jnp.asarray(
                    telemetry["demand_kW"], dtype=jnp.float32
                ),
                "import_price_hist": jnp.asarray(
                    telemetry["import_price_GBP_per_kWh"],
                    dtype=jnp.float32,
                ),
                "export_price_hist": jnp.asarray(
                    telemetry["export_price_GBP_per_kWh"],
                    dtype=jnp.float32,
                ),
                "substation_power_hist": jnp.asarray(
                    next_state.substation_power,
                    dtype=jnp.float32,
                ),
                "v_min_A_hist": jnp.asarray(next_state.v_min_A, dtype=jnp.float32),
                "v_max_A_hist": jnp.asarray(next_state.v_max_A, dtype=jnp.float32),
                "v_min_B_hist": jnp.asarray(next_state.v_min_B, dtype=jnp.float32),
                "v_max_B_hist": jnp.asarray(next_state.v_max_B, dtype=jnp.float32),
                "v_min_C_hist": jnp.asarray(next_state.v_min_C, dtype=jnp.float32),
                "v_max_C_hist": jnp.asarray(next_state.v_max_C, dtype=jnp.float32),
            }
            if has_transmission_rollout:
                step_out.update(
                    {
                        "transmission_voltage_min_hist": jnp.asarray(
                            telemetry[
                                "transmission_constraint_voltage_min_pu"
                            ],
                            dtype=jnp.float32,
                        ),
                        "transmission_voltage_max_hist": jnp.asarray(
                            telemetry[
                                "transmission_constraint_voltage_max_pu"
                            ],
                            dtype=jnp.float32,
                        ),
                        "transmission_voltage_vio_hist": jnp.asarray(
                            jnp.where(
                                active,
                                candidate_step.constraints.raw_global_violations[
                                    "transmission_voltage_pu"
                                ],
                                jnp.zeros_like(
                                    candidate_step.constraints.raw_global_violations[
                                        "transmission_voltage_pu"
                                    ]
                                ),
                            ),
                            dtype=jnp.float32,
                        ),
                        "transmission_lineflow_actual_mva_hist": jnp.asarray(
                            telemetry["transmission_lineflow_actual_MVA"],
                            dtype=jnp.float32,
                        ),
                    }
                )
            next_active = active & ~(
                candidate_step.terminated | candidate_step.truncated
            )
            return (
                next_state,
                next_time_step,
                next_active,
                step_key,
            ), step_out

        next_time_indices = episode_next_time_indices(
            num_steps=episode_length,
            episode_length=episode_length,
        )
        _, traj = jax.lax.scan(
            _step,
            (
                state,
                time_step,
                jnp.asarray(True, dtype=jnp.bool_),
                rollout_key,
            ),
            next_time_indices,
        )
        return traj

    rollout = jax.jit(_collect_rollout)(key, episode_data)
    rollout = jax.device_get(rollout)
    valid_steps = int(np.asarray(rollout["valid"], dtype=np.int32).sum())

    result = {
        "valid_steps": valid_steps,
        "soc_hist": np.asarray(rollout["soc_hist"][:valid_steps], dtype=np.float32).T,
        "indoor_temp_hist": np.asarray(
            rollout["indoor_temp_hist"][:valid_steps], dtype=np.float32
        ).T,
        "gen_p_hist": np.asarray(
            rollout["gen_p_hist"][:valid_steps], dtype=np.float32
        ).T,
        "power_hist": np.asarray(
            rollout["power_hist"][:valid_steps], dtype=np.float32
        ).T,
        # float32 (D, T): authoritative signed contribution used by the backend.
        "device_net_load_hist": np.asarray(
            rollout["device_net_load_hist"][:valid_steps], dtype=np.float32
        ).T,
        "logical_power_hist": np.asarray(
            rollout["logical_power_hist"][:valid_steps], dtype=np.float32
        ).T,
        "solar_hist": np.asarray(
            rollout["solar_hist"][:valid_steps], dtype=np.float32
        ).T,
        "demand_hist": np.asarray(
            rollout["demand_hist"][:valid_steps], dtype=np.float32
        ).T,
        "import_price_hist": np.asarray(
            rollout["import_price_hist"][:valid_steps], dtype=np.float32
        ).T,
        "export_price_hist": np.asarray(
            rollout["export_price_hist"][:valid_steps], dtype=np.float32
        ).T,
        "substation_power_hist": np.asarray(
            rollout["substation_power_hist"][:valid_steps], dtype=np.float32
        ),
        "v_min_A_hist": np.asarray(
            rollout["v_min_A_hist"][:valid_steps], dtype=np.float32
        ),
        "v_max_A_hist": np.asarray(
            rollout["v_max_A_hist"][:valid_steps], dtype=np.float32
        ),
        "v_min_B_hist": np.asarray(
            rollout["v_min_B_hist"][:valid_steps], dtype=np.float32
        ),
        "v_max_B_hist": np.asarray(
            rollout["v_max_B_hist"][:valid_steps], dtype=np.float32
        ),
        "v_min_C_hist": np.asarray(
            rollout["v_min_C_hist"][:valid_steps], dtype=np.float32
        ),
        "v_max_C_hist": np.asarray(
            rollout["v_max_C_hist"][:valid_steps], dtype=np.float32
        ),
    }
    if has_transmission_rollout:
        result.update(
            {
                "transmission_voltage_min_hist": np.asarray(
                    rollout["transmission_voltage_min_hist"][:valid_steps],
                    dtype=np.float32,
                ),
                "transmission_voltage_max_hist": np.asarray(
                    rollout["transmission_voltage_max_hist"][:valid_steps],
                    dtype=np.float32,
                ),
                "transmission_voltage_vio_hist": np.asarray(
                    rollout["transmission_voltage_vio_hist"][:valid_steps],
                    dtype=np.float32,
                ),
                "transmission_lineflow_actual_mva_hist": np.asarray(
                    rollout["transmission_lineflow_actual_mva_hist"][:valid_steps],
                    dtype=np.float32,
                ),
            }
        )
    return result


def print_cmd_power_ranges(env, power_hist):
    for i, agent in enumerate(env.agents):
        p_min = float(jnp.min(power_hist[i]))
        p_max = float(jnp.max(power_hist[i]))
        print(f"  {agent} ({env.agent_types_list[i]}) actual power range: [{p_min:.3f}, {p_max:.3f}]")


def print_grouped_device_power_ranges(env, power_hist):
    for device_idx in range(int(env.num_devices)):
        p_min = float(jnp.min(power_hist[device_idx]))
        p_max = float(jnp.max(power_hist[device_idx]))
        print(
            "  "
            f"{env.device_display_names[device_idx]} actual power range: "
            f"[{p_min:.3f}, {p_max:.3f}]"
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


def plot_grouped_rollout(
    env,
    soc_hist,
    indoor_temp_hist,
    gen_p_hist,
    power_hist,
    solar_hist,
    demand_hist,
    import_price_hist,
    export_price_hist,
    substation_power_hist,
    v_min_A_hist,
    v_max_A_hist,
    v_min_B_hist,
    v_max_B_hist,
    v_min_C_hist,
    v_max_C_hist,
    data_idx,
    save_path=None,
    plot_voltage=True,
    transmission_voltage_min_hist=None,
    transmission_voltage_max_hist=None,
    transmission_voltage_vio_hist=None,
    transmission_lineflow_actual_mva_hist=None,
):
    """Visualize grouped rollout with agent group headings and concrete-device columns."""
    timesteps = np.arange(power_hist.shape[-1])
    T = len(timesteps)
    n_devices = int(env.num_devices)
    demand_by_owner = _profile_history_by_owner(env, "demand", demand_hist)
    solar_by_owner = _profile_history_by_owner(env, "solar", solar_hist)
    backend = env.network_backend
    has_substation_panel = "substation" in env.global_constraint_names
    if has_substation_panel and (
        not hasattr(backend, "substation_cap_kW")
        or not hasattr(backend, "substation_reverse_cap_kW")
    ):
        raise TypeError(
            "The 'substation' task contract requires backend import/export "
            "capacity attributes."
        )
    if isinstance(backend, TransmissionDistributionBackend):
        distribution_backend = backend.distribution
    elif isinstance(backend, DistributionBackend):
        distribution_backend = backend
    else:
        distribution_backend = None
    has_transmission_panel = (
        transmission_voltage_min_hist is not None
        and transmission_voltage_max_hist is not None
        and transmission_lineflow_actual_mva_hist is not None
    )
    if distribution_backend is None:
        network_v_min = np.nan
        network_v_max = np.nan
    else:
        network_v_min = float(distribution_backend.network.v_min)
        network_v_max = float(distribution_backend.network.v_max)

    matplotlib.rcParams.update({"font.size": 13})

    network_rows = 2 if has_transmission_panel else 1
    fig = plt.figure(figsize=(4.0 * n_devices, 13 + 2.6 * (network_rows - 1)))
    gs = fig.add_gridspec(
        4 + network_rows,
        n_devices,
        height_ratios=[1, 1, 1, 1] + [1.2] * network_rows,
    )
    axes = np.empty((4, n_devices), dtype=object)

    for row_idx in range(4):
        for device_idx in range(n_devices):
            axes[row_idx, device_idx] = fig.add_subplot(gs[row_idx, device_idx])

    for device_idx in range(n_devices):
        device_type = env.device_types_list[device_idx]
        device_title = env.device_display_names[device_idx]
        owner_idx = int(env.device_to_agent[device_idx])

        ax = axes[0, device_idx]
        ax.plot(
            timesteps,
            import_price_hist[owner_idx, :T],
            label="Import Price",
        )
        ax.plot(
            timesteps,
            export_price_hist[owner_idx, :T],
            label="Export Price",
        )
        ax.set_title(device_title)
        if device_idx == 0:
            ax.set_ylabel("Price (£/kWh)")
            ax.legend()
        ax.grid(True)

        ax = axes[1, device_idx]
        ax.plot(timesteps, solar_by_owner[owner_idx, :T], label="Solar")
        ax.plot(timesteps, demand_by_owner[owner_idx, :T], label="Demand")
        if device_idx == 0:
            ax.set_ylabel("Power (kW)")
            ax.legend()
        ax.grid(True)

        ax = axes[2, device_idx]
        if device_type == "battery":
            ax.step(timesteps, soc_hist[device_idx, :T], where="post", label="SoC")
            cap = float(env.capacity_list[device_idx])
            ax.axhline(cap, color="r", linestyle="--", label="Max SoC")
            ax.axhline(0.0, color="g", linestyle="--", label="Min SoC")
            if device_idx == 0:
                ax.set_ylabel("SoC (kWh)")
        elif device_type == "heat_pump":
            ax.step(timesteps, indoor_temp_hist[device_idx, :T], where="post", label="Indoor Temp")
            setpoint = float(env.hp_setpoint_list[device_idx])
            deadband = float(env.hp_deadband_list[device_idx])
            ax.axhline(setpoint, color="r", linestyle="--", label="Setpoint")
            ax.axhline(setpoint + deadband, color="gray", linestyle="--", label="Upper Band")
            ax.axhline(setpoint - deadband, color="gray", linestyle="--", label="Lower Band")
            if device_idx == 0:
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

        ax = axes[3, device_idx]
        if device_type == "battery":
            limit_p = float(env.max_power_list[device_idx])
            min_p = -limit_p
            max_p = limit_p
        elif device_type == "heat_pump":
            max_p = float(env.max_power_list[device_idx])
            min_p = 0.0
        elif device_type == "gen":
            gen_obj = env.all_device_instances[device_idx]
            min_p = float(jnp.asarray(gen_obj.p_min).reshape(-1)[0])
            max_p = float(jnp.asarray(gen_obj.p_max).reshape(-1)[0])
        else:
            min_p = None
            max_p = None
        if min_p is not None and max_p is not None:
            ax.axhline(max_p, color="r", linestyle="--", label="Max Power")
            ax.axhline(min_p, color="g", linestyle="--", label="Min Power")
            ax.step(
                timesteps,
                power_hist[device_idx, :T],
                where="post",
                label="Actual Power",
                zorder=3,
            )
        elif env.device_specs_by_type[device_type].controllable:
            ax.step(
                timesteps,
                power_hist[device_idx, :T],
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
        if device_idx == 0:
            ax.set_ylabel("Power (kW)")
        ax.grid(True)

    for agent_idx, device_indices in enumerate(env.agent_device_indices):
        left_ax = axes[0, int(device_indices[0])]
        right_ax = axes[0, int(device_indices[-1])]
        left = left_ax.get_position().x0
        right = right_ax.get_position().x1
        center = 0.5 * (left + right)
        fig.text(
            center,
            0.985,
            env.agents[agent_idx],
            ha="center",
            va="top",
            fontsize=17,
            fontweight="bold",
        )

    if has_substation_panel:
        ax_sub = fig.add_subplot(gs[4, :])
        ax_sub.step(timesteps, substation_power_hist[:T], where="post",
                    color="steelblue", label="Substation Power")
        sub_cap = float(backend.substation_cap_kW)
        sub_cap_rev = float(backend.substation_reverse_cap_kW)
        ax_sub.axhline(sub_cap, color="r", linestyle="--", label=f"Max Import ({sub_cap:.1f} kW)")
        ax_sub.axhline(-sub_cap_rev, color="g", linestyle="--", label=f"Max Export ({sub_cap_rev:.1f} kW)")
        ax_sub.axhline(0, color="gray", linestyle=":", linewidth=0.8)
        ax_sub.set_ylabel("Substation Power (kW)")
        ax_sub.set_xlabel("Time step")
        ax_sub.legend(loc="upper right")
        ax_sub.grid(True)
    elif plot_voltage:
        voltage_gs = gs[4, :].subgridspec(1, 3)
        ax_volt_a = fig.add_subplot(voltage_gs[0, 0])
        ax_volt_b = fig.add_subplot(voltage_gs[0, 1])
        ax_volt_c = fig.add_subplot(voltage_gs[0, 2])

        ax_volt_a.fill_between(timesteps, v_min_A_hist[:T], v_max_A_hist[:T], color="blue", alpha=0.3, label="Voltage Range")
        ax_volt_a.axhline(network_v_min, color="r", linestyle="--")
        ax_volt_a.axhline(network_v_max, color="r", linestyle="--")
        ax_volt_a.set_ylabel("Phase A (pu)")
        ax_volt_a.set_xlabel("Time step")
        ax_volt_a.grid(True)

        ax_volt_b.fill_between(timesteps, v_min_B_hist[:T], v_max_B_hist[:T], color="green", alpha=0.3, label="Voltage Range")
        ax_volt_b.axhline(network_v_min, color="r", linestyle="--")
        ax_volt_b.axhline(network_v_max, color="r", linestyle="--")
        ax_volt_b.set_ylabel("Phase B (pu)")
        ax_volt_b.set_xlabel("Time step")
        ax_volt_b.grid(True)

        ax_volt_c.fill_between(timesteps, v_min_C_hist[:T], v_max_C_hist[:T], color="orange", alpha=0.3, label="Voltage Range")
        ax_volt_c.axhline(network_v_min, color="r", linestyle="--")
        ax_volt_c.axhline(network_v_max, color="r", linestyle="--")
        ax_volt_c.set_ylabel("Phase C (pu)")
        ax_volt_c.set_xlabel("Time step")
        ax_volt_c.grid(True)

    if has_transmission_panel:
        transmission_gs = gs[5, :].subgridspec(1, 4)
        ax_trans_v = fig.add_subplot(transmission_gs[0, 0])
        ax_trans_flow = fig.add_subplot(transmission_gs[0, 1])
        ax_trans_vio = fig.add_subplot(transmission_gs[0, 2])
        ax_trans_flow_vio = fig.add_subplot(transmission_gs[0, 3])

        trans_v_min_limit = float(
            getattr(env.env_params, "transmission_v_min", 0.94)
        )
        trans_v_max_limit = float(
            getattr(env.env_params, "transmission_v_max", 1.06)
        )
        if not isinstance(backend, TransmissionDistributionBackend):
            raise TypeError(
                "Transmission histories require a "
                "TransmissionDistributionBackend."
            )
        line_mva_limit = float(backend.transmission.line_mva_limit)
        if line_mva_limit > 0:
            transmission_lineflow_vio = np.maximum(
                transmission_lineflow_actual_mva_hist[:T] - line_mva_limit,
                0.0,
            )
        else:
            transmission_lineflow_vio = np.zeros_like(
                transmission_lineflow_actual_mva_hist[:T]
            )

        ax_trans_v.fill_between(
            timesteps,
            transmission_voltage_min_hist[:T],
            transmission_voltage_max_hist[:T],
            color="purple",
            alpha=0.25,
            label="Voltage range",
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
            transmission_lineflow_actual_mva_hist[:T],
            where="post",
            color="teal",
            label="Max lineflow",
        )
        if line_mva_limit > 0:
            ax_trans_flow.axhline(
                line_mva_limit,
                color="r",
                linestyle="--",
                label=f"Limit ({line_mva_limit:.1f} MVA)",
            )
        ax_trans_flow.set_title("Transmission Lineflow Constraint")
        ax_trans_flow.set_ylabel("Lineflow (MVA)")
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
            label="Lineflow violation (MVA)",
        )
        ax_trans_flow_vio.set_title("Lineflow Violation")
        ax_trans_flow_vio.set_ylabel("Violation (MVA)")
        ax_trans_flow_vio.set_xlabel("Time step")
        ax_trans_flow_vio.legend(loc="best")
        ax_trans_flow_vio.grid(True)

    plt.tight_layout(rect=(0, 0, 1, 0.965))
    if save_path is None:
        save_path = Path(__file__).resolve().parent / "figures" / "env_network_rollout_grouped.png"
        save_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        save_path = Path(save_path)
    plt.savefig(str(save_path))
    print(f"\nGrouped rollout plot saved to {save_path}")
    plt.show()


def plot_rollout(env, rollout, data_idx, save_path):
    plot_grouped_rollout(
        env,
        rollout["soc_hist"],
        rollout["indoor_temp_hist"],
        rollout["gen_p_hist"],
        rollout["power_hist"],
        rollout["solar_hist"],
        rollout["demand_hist"],
        rollout["import_price_hist"],
        rollout["export_price_hist"],
        rollout["substation_power_hist"],
        rollout["v_min_A_hist"],
        rollout["v_max_A_hist"],
        rollout["v_min_B_hist"],
        rollout["v_max_B_hist"],
        rollout["v_min_C_hist"],
        rollout["v_max_C_hist"],
        data_idx=data_idx,
        save_path=save_path,
        transmission_voltage_min_hist=rollout.get("transmission_voltage_min_hist"),
        transmission_voltage_max_hist=rollout.get("transmission_voltage_max_hist"),
        transmission_voltage_vio_hist=rollout.get("transmission_voltage_vio_hist"),
        transmission_lineflow_actual_mva_hist=rollout.get(
            "transmission_lineflow_actual_mva_hist"
        ),
    )


def run_and_plot_rollout(
    env,
    action_fn,
    key,
    data_idx,
    save_path,
    init_state_arrays: tuple[jnp.ndarray, ...] | None = None,
):
    print("\nRunning visualization rollout...")
    rollout = collect_rollout(
        env,
        action_fn,
        key,
        data_idx=data_idx,
        init_state_arrays=init_state_arrays,
    )
    print("Formatting data...")
    print_cmd_power_ranges(env, rollout["logical_power_hist"])
    print_grouped_device_power_ranges(env, rollout["power_hist"])
    print("Generating Rollout Plot...")
    plot_rollout(env, rollout, data_idx=data_idx, save_path=save_path)
    return rollout


def animate_rollout(
    env,
    rollout,
    data_idx,
    save_path=None,
    fps: int = 4,
    dpi: int = 140,
    show: bool = True,
    show_bus_labels: bool = True,
    show_device_labels: bool = False,
):
    from .rollout_grid_animation import animate_rollout_grid

    return animate_rollout_grid(
        env,
        rollout,
        data_idx=int(data_idx),
        save_path=save_path,
        fps=int(fps),
        dpi=int(dpi),
        show=show,
        show_bus_labels=show_bus_labels,
        show_device_labels=show_device_labels,
    )


def run_and_animate_rollout(
    env,
    action_fn,
    key,
    data_idx,
    save_path,
    init_state_arrays: tuple[jnp.ndarray, ...] | None = None,
    fps: int = 4,
    dpi: int = 140,
    show: bool = True,
    show_bus_labels: bool = True,
    show_device_labels: bool = False,
):
    print("\nRunning visualization rollout for animation...")
    rollout = collect_rollout(
        env,
        action_fn,
        key,
        data_idx=data_idx,
        init_state_arrays=init_state_arrays,
    )
    print("Formatting data...")
    print_cmd_power_ranges(env, rollout["logical_power_hist"])
    print_grouped_device_power_ranges(env, rollout["power_hist"])
    print("Generating Rollout Animation...")
    animate_rollout(
        env,
        rollout,
        data_idx=data_idx,
        save_path=save_path,
        fps=fps,
        dpi=dpi,
        show=show,
        show_bus_labels=show_bus_labels,
        show_device_labels=show_device_labels,
    )
    return rollout


def plot_rollout_from_cached_day(
    cache_path: str | Path | np.lib.npyio.NpzFile,
    day_idx: int,
    save_path: str | Path,
    normalize_power: bool = False,
    figure_dpi: float = 110.0,
    save_dpi: float = 220.0,
    show: bool = True,
    N_plot: int = 2,
    max_agents_per_row: int | None = None,
):
    """
    Plot rollout-style figure directly from cached npz outputs.
    No environment construction or stepping is required.

    Expected cached keys are generated by evaluate_stateful_episodes.py.
    When many agents are selected, agent subplots are wrapped into multiple rows.
    """

    if N_plot > 50:
        save_dpi /= 3
        figure_dpi /= 3

    owned_cache = False
    if isinstance(cache_path, (str, Path)):
        cache = np.load(str(cache_path), allow_pickle=False)
        owned_cache = True
    else:  # np.lib.npyio.NpzFile
        cache = cache_path

    try:
        required = [
            "soc_hist",
            "indoor_temp_hist",
            "gen_p_hist",
            "actual_power",
            "solar_hist",
            "demand_hist",
            "demand_owner_indices",
            "substation_power_hist",
            "v_min_A_hist",
            "v_max_A_hist",
            "v_min_B_hist",
            "v_max_B_hist",
            "v_min_C_hist",
            "v_max_C_hist",
            "p_imp_hist",
            "p_exp_hist",
            "solar_owner_indices",
            "agent_types",
            "capacity_list",
            "max_power_list",
            "hp_setpoint_list",
            "hp_deadband_list",
            "gen_p_min_list",
            "gen_p_max_list",
            "network_v_min",
            "network_v_max",
        ]
        missing = [k for k in required if k not in cache.files]
        if missing:
            raise KeyError(
                "Missing cached keys for rollout plotting: " +
                f"{missing}. Re-run 30-day evaluation with the current code."
            )

        power_all = np.asarray(cache["actual_power"], dtype=np.float32)  # [D, T, N]
        D, T, N = power_all.shape

        if N_plot > N:
            print(f"Warning: N_plot ({N_plot}) > N ({N}), setting N_plot = N")
            N_plot = N

        day = int(np.clip(day_idx, 0, D - 1))
        t = np.arange(T)

        agent_types_raw = np.asarray(cache["agent_types"])
        agent_types = []
        for a in agent_types_raw.tolist():
            if isinstance(a, bytes):
                agent_types.append(a.decode("utf-8"))
            else:
                agent_types.append(str(a))
        if len(agent_types) != N:
            raise ValueError(f"agent_types length mismatch: expected {N}, got {len(agent_types)}")

        capacity_list = np.asarray(cache["capacity_list"], dtype=np.float32)
        max_power_list = np.asarray(cache["max_power_list"], dtype=np.float32)
        hp_setpoint_list = np.asarray(cache["hp_setpoint_list"], dtype=np.float32)
        hp_deadband_list = np.asarray(cache["hp_deadband_list"], dtype=np.float32)
        gen_p_min_list = np.asarray(cache["gen_p_min_list"], dtype=np.float32)
        gen_p_max_list = np.asarray(cache["gen_p_max_list"], dtype=np.float32)
        network_v_min = float(np.asarray(cache["network_v_min"], dtype=np.float32).reshape(-1)[0])
        network_v_max = float(np.asarray(cache["network_v_max"], dtype=np.float32).reshape(-1)[0])
        # Filter all per-agent arrays to keep at most N_plot devices per DER type.
        selected_indices = []
        type_counts = {}
        for idx, a_type in enumerate(agent_types):
            count = type_counts.get(a_type, 0)
            if count < N_plot:
                selected_indices.append(idx)
                type_counts[a_type] = count + 1

        N = len(selected_indices)
        render_inline = bool(show and N <= 10)
        if show and not render_inline:
            print(
                f"Skipping inline rendering because N={N} > 10. "
                "The figure will still be saved to disk."
            )
        agent_types = [agent_types[i] for i in selected_indices]
        capacity_list = capacity_list[selected_indices]
        max_power_list = max_power_list[selected_indices]
        hp_setpoint_list = hp_setpoint_list[selected_indices]
        hp_deadband_list = hp_deadband_list[selected_indices]
        gen_p_min_list = gen_p_min_list[selected_indices]
        gen_p_max_list = gen_p_max_list[selected_indices]

        soc_hist = np.asarray(cache["soc_hist"][day], dtype=np.float32).T[selected_indices, :]
        indoor_temp_hist = np.asarray(cache["indoor_temp_hist"][day], dtype=np.float32).T[selected_indices, :]
        power_hist = np.asarray(cache["actual_power"][day], dtype=np.float32).T[selected_indices, :]
        solar_profiles = np.asarray(
            cache["solar_hist"][day], dtype=np.float32
        ).T
        demand_profiles = np.asarray(
            cache["demand_hist"][day], dtype=np.float32
        ).T
        solar_by_owner = np.zeros((len(agent_types_raw), T), dtype=np.float32)
        demand_by_owner = np.zeros((len(agent_types_raw), T), dtype=np.float32)
        np.add.at(
            solar_by_owner,
            np.asarray(cache["solar_owner_indices"], dtype=np.int32),
            solar_profiles,
        )
        np.add.at(
            demand_by_owner,
            np.asarray(cache["demand_owner_indices"], dtype=np.int32),
            demand_profiles,
        )
        solar_hist = solar_by_owner[selected_indices, :]
        demand_hist = demand_by_owner[selected_indices, :]
        p_imp_hist = np.asarray(cache["p_imp_hist"][day], dtype=np.float32).T[selected_indices, :]
        p_exp_hist = np.asarray(cache["p_exp_hist"][day], dtype=np.float32).T[selected_indices, :]

        # We no longer plot substation power, but we extract A/B/C voltages
        v_min_A_hist = np.asarray(cache["v_min_A_hist"][day], dtype=np.float32)
        v_max_A_hist = np.asarray(cache["v_max_A_hist"][day], dtype=np.float32)
        v_min_B_hist = np.asarray(cache["v_min_B_hist"][day], dtype=np.float32)
        v_max_B_hist = np.asarray(cache["v_max_B_hist"][day], dtype=np.float32)
        v_min_C_hist = np.asarray(cache["v_min_C_hist"][day], dtype=np.float32)
        v_max_C_hist = np.asarray(cache["v_max_C_hist"][day], dtype=np.float32)

        power_scale = np.ones((N,), dtype=np.float32)
        power_ylabel = "Power (kW)"
        if max_agents_per_row is None:
            if N <= 20:
                max_agents_per_row = N
            elif N <= 200:
                max_agents_per_row = 20
            elif N <= 600:
                max_agents_per_row = 24
            else:
                max_agents_per_row = 25
        max_agents_per_row = max(1, min(int(max_agents_per_row), N))
        agent_row_count = int(np.ceil(N / max_agents_per_row))
        if agent_row_count > 1:
            print(
                "Wrapping rollout plot across " +
                f"{agent_row_count} rows with up to {max_agents_per_row} agents per row."
            )
        base_font_size = 16 if N <= 10 else 12 if N <= 40 else 10
        title_font_size = base_font_size if N <= 40 else max(base_font_size - 1, 8)
        title_pad = 6.0 if N <= 40 else 3.5 if N <= 120 else 2.0
        agent_col_width = 3.0 if agent_row_count == 1 else 2.2 if N <= 200 else 2.0
        agent_block_height = 5.4 if agent_row_count == 1 else 5.0 if N <= 200 else 5.3
        voltage_row_height = 1.8
        outer_hspace = 0.16 if agent_row_count == 1 else 0.24 if N <= 200 else 0.34
        inner_hspace = 0.16 if N <= 40 else 0.18 if N <= 200 else 0.2
        hide_intermediate_xticks = agent_row_count > 1

        type_abbrev = {
            "battery": "bat",
            "heat_pump": "hp",
            "gen": "gen",
        }

        def _format_agent_title(agent_idx: int, agent_type: str) -> str:
            if N <= 80:
                return f"agent_{agent_idx} ({agent_type})"
            short_type = type_abbrev.get(agent_type, agent_type[:6])
            return f"a{agent_idx} {short_type}"

        with matplotlib.rc_context(
            {
                "font.size": base_font_size,
                "figure.dpi": figure_dpi,
                "path.simplify": True,
                "path.simplify_threshold": 1.0,
                "agg.path.chunksize": 10000,
            }
        ):
            fig = plt.figure(
                figsize=(
                    agent_col_width * max_agents_per_row,
                    agent_block_height * agent_row_count + voltage_row_height,
                ),
                dpi=figure_dpi,
            )
            outer_gs = fig.add_gridspec(
                nrows=agent_row_count + 1,
                ncols=1,
                height_ratios=[1.0] * agent_row_count + [voltage_row_height / agent_block_height],
                hspace=outer_hspace,
            )
            axes = np.empty((4, N), dtype=object)
            agent_row_specs = [
                outer_gs[grid_row, 0].subgridspec(
                    4,
                    max_agents_per_row,
                    hspace=inner_hspace,
                    wspace=0.18,
                )
                for grid_row in range(agent_row_count)
            ]
            for aidx in range(N):
                grid_row = aidx // max_agents_per_row
                grid_col = aidx % max_agents_per_row
                for row in range(4):
                    sharex_ax = axes[0, aidx] if row > 0 else None
                    axes[row, aidx] = fig.add_subplot(
                        agent_row_specs[grid_row][row, grid_col],
                        sharex=sharex_ax,
                    )
                    if row < 3 or (hide_intermediate_xticks and grid_row < agent_row_count - 1):
                        axes[row, aidx].tick_params(axis="x", labelbottom=False)
            for aidx in range(N):
                a_type = agent_types[aidx]
                agent_name = _format_agent_title(aidx, a_type)
                is_row_leader = (aidx % max_agents_per_row) == 0

                ax = axes[0, aidx]
                ax.plot(t, p_imp_hist[aidx, :], label="Import Price")
                ax.plot(t, p_exp_hist[aidx, :], label="Export Price")
                ax.set_title(agent_name, fontsize=title_font_size, pad=title_pad)
                if aidx == 0:
                    ax.legend()
                if is_row_leader:
                    ax.set_ylabel("Price (£/kWh)")
                ax.grid(True)

                ax = axes[1, aidx]
                ax.plot(t, solar_hist[aidx, :], label="Solar")
                ax.plot(t, demand_hist[aidx, :], label="Demand")
                if aidx == 0:
                    ax.legend()
                if is_row_leader:
                    ax.set_ylabel("Power (kW)")
                ax.grid(True)

                ax = axes[2, aidx]
                if a_type == "battery":
                    cap = float(capacity_list[aidx]) if aidx < len(capacity_list) else 1.0
                    ax.step(t, soc_hist[aidx, :], where="post", label="SoC")
                    ax.axhline(cap, color="r", linestyle="--")
                    ax.axhline(0, color="g", linestyle="--")
                    if is_row_leader:
                        ax.set_ylabel("SoC (kWh)")
                    ax.grid(True)
                elif a_type == "heat_pump":
                    setpoint = float(hp_setpoint_list[aidx]) if aidx < len(hp_setpoint_list) else 20.0
                    deadband = float(hp_deadband_list[aidx]) if aidx < len(hp_deadband_list) else 1.0
                    ax.step(t, indoor_temp_hist[aidx, :], where="post", label="Indoor Temp")
                    ax.axhline(setpoint, color="r", linestyle="--")
                    ax.axhline(setpoint + deadband, color="gray", linestyle="--")
                    ax.axhline(setpoint - deadband, color="gray", linestyle="--")
                    if is_row_leader:
                        ax.set_ylabel("Indoor Temp (degC)")
                    ax.grid(True)
                elif a_type == "gen":
                    pass

                ax = axes[3, aidx]
                max_p = float(max_power_list[aidx]) if aidx < len(max_power_list) else 1.0
                if a_type == "battery":
                    min_p = -max_p
                elif a_type == "heat_pump":
                    min_p = 0.0
                elif a_type == "gen":
                    min_p = float(gen_p_min_list[aidx])
                    max_p = float(gen_p_max_list[aidx])
                else:
                    min_p = 0.0
                max_p_n = max_p / power_scale[aidx]
                min_p_n = min_p / power_scale[aidx]
                ax.axhline(max_p_n, color="r", linestyle="--")
                ax.axhline(min_p_n, color="g", linestyle="--")
                ax.step(t, power_hist[aidx, :], where="post", label="Actual Power", zorder=3)
                if is_row_leader:
                    ax.set_ylabel(power_ylabel)
                ax.grid(True)

            sub_gs = outer_gs[agent_row_count, 0].subgridspec(1, 3, wspace=0.28)
            ax_volt_a = fig.add_subplot(sub_gs[0, 0])
            ax_volt_b = fig.add_subplot(sub_gs[0, 1])
            ax_volt_c = fig.add_subplot(sub_gs[0, 2])

            # Phase A
            ax_volt_a.fill_between(t, v_min_A_hist, v_max_A_hist, color="blue", alpha=0.3, label="Voltage Range")
            ax_volt_a.axhline(network_v_min, color="r", linestyle="--")
            ax_volt_a.axhline(network_v_max, color="r", linestyle="--")
            ax_volt_a.set_ylabel("Phase A (p.u.)")
            ax_volt_a.set_xlabel("Time step")
            ax_volt_a.grid(True)

            # Phase B
            ax_volt_b.fill_between(t, v_min_B_hist, v_max_B_hist, color="green", alpha=0.3, label="Voltage Range")
            ax_volt_b.axhline(network_v_min, color="r", linestyle="--")
            ax_volt_b.axhline(network_v_max, color="r", linestyle="--")
            ax_volt_b.set_ylabel("Phase B (p.u.)")
            ax_volt_b.set_xlabel("Time step")
            ax_volt_b.grid(True)

            # Phase C
            ax_volt_c.fill_between(t, v_min_C_hist, v_max_C_hist, color="orange", alpha=0.3, label="Voltage Range")
            ax_volt_c.axhline(network_v_min, color="r", linestyle="--")
            ax_volt_c.axhline(network_v_max, color="r", linestyle="--")
            ax_volt_c.set_ylabel("Phase C (p.u.)")
            ax_volt_c.set_xlabel("Time step")
            ax_volt_c.grid(True)

            left_margin = 0.03 if N <= 120 else 0.022
            bottom_margin = 0.055 if agent_row_count == 1 else 0.04
            fig.subplots_adjust(
                left=left_margin,
                right=0.998,
                top=0.985,
                bottom=bottom_margin,
            )
            save_path = str(save_path)
            fig.savefig(save_path, dpi=save_dpi, bbox_inches="tight", pad_inches=0.03)
            print(f"\nPlot saved to {save_path}")
            if render_inline:
                plt.show()
            else:
                plt.close(fig)
    finally:
        if owned_cache:
            _ = cache.close()
