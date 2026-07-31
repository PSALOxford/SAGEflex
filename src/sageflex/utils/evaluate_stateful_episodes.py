"""
Utilities for stateful multi-day evaluation with end-state carry-over.

Split membership may be randomized, so adjacent evaluated episodes are not
necessarily adjacent calendar days in the source data.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from sageflex.algorithms.util import episode_next_time_indices, slice_episode_step
from sageflex.envs.distnet_env import DistNetEnv

def _to_jax_init_state_arrays(
    init_state_arrays: tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray],
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    return (
        jnp.asarray(init_state_arrays[0], dtype=jnp.float32),
        jnp.asarray(init_state_arrays[1], dtype=jnp.float32),
        jnp.asarray(init_state_arrays[2], dtype=jnp.float32),
    )


def _stack_agent_dict(
    values: dict[str, Any],
    agent_names: tuple[str, ...],
) -> jnp.ndarray:
    return jnp.stack(
        [jnp.asarray(values[agent], dtype=jnp.float32) for agent in agent_names],
        axis=0,
    )


def run_stateful_evaluation(
    env: DistNetEnv,
    action_fn: Callable[[dict[str, jnp.ndarray], Any, jnp.ndarray], tuple[dict[str, jnp.ndarray], jnp.ndarray]],
    key: jnp.ndarray,
    num_days: int = 30,
    start_day: int = 0,
    init_state_arrays: tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray] | None = None,
    save_prefix: str | None = None,
    violation_eps: float = 1e-8,
):
    """
    Evaluate ordered split episodes with end-state carry-over.

    Args:
        env: DistNetEnv in test mode.
        action_fn: callable(obs, state, key) -> (actions_dict, next_key)
        key: JAX PRNG key.
        num_days: number of split episodes to evaluate.
        start_day: day index inside env test split.
        init_state_arrays: optional initial (soc, indoor_temp, gen_p_prev).
        save_prefix: output path prefix, e.g. "results/stateful_eval_xxx".
        violation_eps: threshold for counting a violation event.
    """
    if num_days <= 0:
        raise ValueError(f"num_days must be positive, got {num_days}")

    provider_split = "test" if env.mode == "test" else "train"
    effective_days = env.episode_provider.get_split_episode_count(provider_split)
    if effective_days <= 0:
        raise ValueError("Environment has empty dataset slice for this mode.")

    num_days = int(min(num_days, effective_days))
    day_indices = [int((start_day + i) % effective_days) for i in range(num_days)]
    day_episodes = [
        env.episode_provider.get_episode(day_index, split=provider_split)
        for day_index in day_indices
    ]
    episode_batch = jax.tree.map(
        lambda *values: jnp.stack(values, axis=0),
        *day_episodes,
    )

    if init_state_arrays is None:
        day_init_state = env._default_init_state_arrays(perturb=False)
    else:
        day_init_state = init_state_arrays
    day_init_state = _to_jax_init_state_arrays(day_init_state)
    agent_names = tuple(env.agents)
    num_agents = int(env.num_agents)
    episode_length = int(env.episode_length)
    global_constraint_names = tuple(getattr(env, "global_constraint_names", ()))
    if len(global_constraint_names) == 0:
        raise ValueError("Environment must expose at least one global constraint.")
    global_constraint_original_names = getattr(
        env,
        "global_constraint_original_names",
        {},
    )
    global_original_keys = tuple(
        str(
            global_constraint_original_names.get(
                name,
                "voltage_pu" if name == "voltage" else name,
            )
        )
        for name in global_constraint_names
    )
    primary_global_constraint_name = str(global_constraint_names[0])
    primary_global_original_key = str(global_original_keys[0])

    def _run_eval(eval_key, init_state, episodes):
        def _run_day(carry, episode_data):
            day_key, day_init_state = carry
            day_key, reset_key = jax.random.split(day_key)
            initial_step = slice_episode_step(episode_data, 0)
            obs, state = env.reset(
                reset_key,
                episode_step=initial_step,
                init_state_arrays=day_init_state,
            )

            def _step(step_carry, next_time_index):
                curr_obs, curr_state, step_key = step_carry
                actions_dict, step_key = action_fn(curr_obs, curr_state, step_key)
                raw_action_batch = _stack_agent_dict(actions_dict, agent_names).reshape((num_agents, -1))
                _, agent_power = env._compute_actual_power_from_actions(curr_state, actions_dict)

                step_key, env_step_key = jax.random.split(step_key)
                next_episode_step = slice_episode_step(
                    episode_data,
                    next_time_index,
                )
                next_obs, next_state, _, _, infos = env.step_env(
                    env_step_key,
                    curr_state,
                    actions_dict,
                    next_episode_step,
                )

                step_out = {
                    "raw_actions": raw_action_batch.astype(jnp.float32),
                    "actual_power": jnp.asarray(agent_power, dtype=jnp.float32),
                    "soc": jnp.asarray(next_state.soc, dtype=jnp.float32),
                    "indoor_temp": jnp.asarray(next_state.indoor_temp, dtype=jnp.float32),
                    "gen_p_prev": jnp.asarray(next_state.gen_p_prev, dtype=jnp.float32),
                    "demand": jnp.asarray(curr_state.demand, dtype=jnp.float32),
                    "solar": jnp.asarray(curr_state.solar, dtype=jnp.float32),
                    "p_imp": jnp.asarray(curr_state.p_imp, dtype=jnp.float32),
                    "p_exp": jnp.asarray(curr_state.p_exp, dtype=jnp.float32),
                    "substation_power": jnp.asarray(next_state.substation_power, dtype=jnp.float32),
                    "v_min_A": jnp.asarray(next_state.v_min_A, dtype=jnp.float32),
                    "v_max_A": jnp.asarray(next_state.v_max_A, dtype=jnp.float32),
                    "v_min_B": jnp.asarray(next_state.v_min_B, dtype=jnp.float32),
                    "v_max_B": jnp.asarray(next_state.v_max_B, dtype=jnp.float32),
                    "v_min_C": jnp.asarray(next_state.v_min_C, dtype=jnp.float32),
                    "v_max_C": jnp.asarray(next_state.v_max_C, dtype=jnp.float32),
                    "step_cost": jnp.sum(infos["original"]["agent_costs_GBP"]),
                    "step_global_vio": jnp.stack(
                        [
                            infos["original"]["global_constraints"][key]
                            for key in global_original_keys
                        ]
                    ),
                    "step_end_battery_vio": jnp.sum(infos["original"]["agent_constraints"]["soc_end_kWh"]),
                    "step_end_hp_vio": jnp.sum(infos["original"]["agent_constraints"]["temp_end_degC"]),
                }
                return (next_obs, next_state, step_key), step_out

            next_time_indices = episode_next_time_indices(
                num_steps=episode_length,
                episode_length=episode_length,
            )
            (_, final_state, day_key), traj = jax.lax.scan(
                _step,
                (obs, state, day_key),
                next_time_indices,
            )

            day_end_battery_vio = traj["step_end_battery_vio"][-1]
            day_end_hp_vio = traj["step_end_hp_vio"][-1]
            day_out = {
                "raw_actions": traj["raw_actions"],
                "actual_power": traj["actual_power"],
                "aggregate_dispatch": jnp.sum(traj["actual_power"], axis=1),
                "end_soc": jnp.asarray(final_state.soc, dtype=jnp.float32),
                "end_indoor_temp": jnp.asarray(final_state.indoor_temp, dtype=jnp.float32),
                "end_gen_p": jnp.asarray(final_state.gen_p_prev, dtype=jnp.float32),
                "soc_hist": traj["soc"],
                "indoor_temp_hist": traj["indoor_temp"],
                "gen_p_hist": traj["gen_p_prev"],
                "demand_hist": traj["demand"],
                "solar_hist": traj["solar"],
                "p_imp_hist": traj["p_imp"],
                "p_exp_hist": traj["p_exp"],
                "substation_power_hist": traj["substation_power"],
                "v_min_A_hist": traj["v_min_A"],
                "v_max_A_hist": traj["v_max_A"],
                "v_min_B_hist": traj["v_min_B"],
                "v_max_B_hist": traj["v_max_B"],
                "v_min_C_hist": traj["v_min_C"],
                "v_max_C_hist": traj["v_max_C"],
                "daily_cost": jnp.sum(traj["step_cost"]),
                "daily_global_vio": jnp.sum(traj["step_global_vio"], axis=0),
                "daily_global_step_violation_count": jnp.sum(
                    traj["step_global_vio"] > violation_eps,
                    axis=0,
                    dtype=jnp.int32,
                ),
                "daily_end_battery_vio": day_end_battery_vio,
                "daily_end_hp_vio": day_end_hp_vio,
                "daily_end_total_vio": day_end_battery_vio + day_end_hp_vio,
            }
            next_init_state = (
                jnp.asarray(final_state.soc, dtype=jnp.float32),
                jnp.asarray(final_state.indoor_temp, dtype=jnp.float32),
                jnp.asarray(final_state.gen_p_prev, dtype=jnp.float32),
            )
            return (day_key, next_init_state), day_out

        (_, _), eval_out = jax.lax.scan(
            _run_day,
            (eval_key, init_state),
            episodes,
        )
        return eval_out

    eval_out = jax.jit(_run_eval)(key, day_init_state, episode_batch)
    eval_out = jax.device_get(eval_out)

    raw_actions_arr = np.asarray(eval_out["raw_actions"], dtype=np.float32)
    actual_power_arr = np.asarray(eval_out["actual_power"], dtype=np.float32)
    aggregate_dispatch_arr = np.asarray(eval_out["aggregate_dispatch"], dtype=np.float32)
    end_soc_arr = np.asarray(eval_out["end_soc"], dtype=np.float32)
    end_indoor_temp_arr = np.asarray(eval_out["end_indoor_temp"], dtype=np.float32)
    end_gen_p_arr = np.asarray(eval_out["end_gen_p"], dtype=np.float32)
    soc_hist_arr = np.asarray(eval_out["soc_hist"], dtype=np.float32)
    indoor_temp_hist_arr = np.asarray(eval_out["indoor_temp_hist"], dtype=np.float32)
    gen_p_hist_arr = np.asarray(eval_out["gen_p_hist"], dtype=np.float32)
    demand_hist_arr = np.asarray(eval_out["demand_hist"], dtype=np.float32)
    solar_hist_arr = np.asarray(eval_out["solar_hist"], dtype=np.float32)
    p_imp_hist_arr = np.asarray(eval_out["p_imp_hist"], dtype=np.float32)
    p_exp_hist_arr = np.asarray(eval_out["p_exp_hist"], dtype=np.float32)
    substation_power_hist_arr = np.asarray(eval_out["substation_power_hist"], dtype=np.float32)
    v_min_A_hist_arr = np.asarray(eval_out["v_min_A_hist"], dtype=np.float32)
    v_max_A_hist_arr = np.asarray(eval_out["v_max_A_hist"], dtype=np.float32)
    v_min_B_hist_arr = np.asarray(eval_out["v_min_B_hist"], dtype=np.float32)
    v_max_B_hist_arr = np.asarray(eval_out["v_max_B_hist"], dtype=np.float32)
    v_min_C_hist_arr = np.asarray(eval_out["v_min_C_hist"], dtype=np.float32)
    v_max_C_hist_arr = np.asarray(eval_out["v_max_C_hist"], dtype=np.float32)

    daily_cost = np.asarray(eval_out["daily_cost"], dtype=np.float32)
    daily_global_vio = np.asarray(eval_out["daily_global_vio"], dtype=np.float32)
    daily_global_step_violation_count = np.asarray(
        eval_out["daily_global_step_violation_count"],
        dtype=np.int32,
    )
    daily_end_battery_vio = np.asarray(eval_out["daily_end_battery_vio"], dtype=np.float32)
    daily_end_hp_vio = np.asarray(eval_out["daily_end_hp_vio"], dtype=np.float32)
    daily_end_total_vio = np.asarray(eval_out["daily_end_total_vio"], dtype=np.float32)

    daily_metrics = {
        "eval_day": np.arange(num_days, dtype=np.int32),
        "data_idx": np.asarray(day_indices, dtype=np.int32),
        "daily_cost": daily_cost,
        "daily_global_vio": daily_global_vio[:, 0],
        "daily_global_step_violation_count": daily_global_step_violation_count[:, 0],
        "daily_end_battery_vio": daily_end_battery_vio,
        "daily_end_hp_vio": daily_end_hp_vio,
        "daily_end_total_vio": daily_end_total_vio,
    }
    for i, name in enumerate(global_constraint_names):
        daily_metrics[f"daily_{name}_vio"] = daily_global_vio[:, i]
        daily_metrics[f"daily_{name}_step_violation_count"] = (
            daily_global_step_violation_count[:, i]
        )
    daily_metrics_df = pd.DataFrame(daily_metrics)

    total_global_step_viol = int(daily_global_step_violation_count[:, 0].sum())
    total_end_state_viol = int(np.sum(daily_end_total_vio > violation_eps))
    total_end_battery_viol = int(np.sum(daily_end_battery_vio > violation_eps))
    total_end_hp_viol = int(np.sum(daily_end_hp_vio > violation_eps))

    total_steps = int(num_days * env.episode_length)
    total_end_days = int(num_days)
    global_mag = float(daily_metrics_df["daily_global_vio"].mean())
    end_bat_mag = float(daily_metrics_df["daily_end_battery_vio"].mean())
    end_hp_mag = float(daily_metrics_df["daily_end_hp_vio"].mean())
    end_total_mag = float(daily_metrics_df["daily_end_total_vio"].mean())
    overall_freq_denom = float(total_steps + total_end_days)
    overall_freq_num = float(total_global_step_viol + total_end_state_viol)

    summary_metrics = {
        "num_days": int(num_days),
        "episode_length": int(env.episode_length),
        "num_agents": int(env.num_agents),
        "start_day": int(start_day),
        "global_constraint_name": primary_global_constraint_name,
        "global_constraint_original_key": primary_global_original_key,
        "global_step_violation_frequency": float(total_global_step_viol / max(1, total_steps)),
        "global_violation_magnitude": global_mag,
        "end_state_violation_frequency": float(total_end_state_viol / max(1, total_end_days)),
        "end_state_violation_magnitude": end_total_mag,
        "end_state_battery_violation_frequency": float(total_end_battery_viol / max(1, total_end_days)),
        "end_state_battery_violation_magnitude": end_bat_mag,
        "end_state_hp_violation_frequency": float(total_end_hp_viol / max(1, total_end_days)),
        "end_state_hp_violation_magnitude": end_hp_mag,
        "overall_violation_frequency": float(overall_freq_num / max(1.0, overall_freq_denom)),
        "total_cost": float(daily_metrics_df["daily_cost"].sum()),
        "mean_daily_cost": float(daily_metrics_df["daily_cost"].mean()),
    }
    for i, name in enumerate(global_constraint_names):
        summary_metrics[f"{name}_step_violation_frequency"] = float(
            daily_global_step_violation_count[:, i].sum() / max(1, total_steps)
        )
        summary_metrics[f"{name}_violation_magnitude"] = float(
            daily_global_vio[:, i].mean()
        )

    output_files = {}
    if save_prefix:
        save_dir = os.path.dirname(save_prefix)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)

        daily_metrics_path = f"{save_prefix}_daily_metrics.csv"
        summary_path = f"{save_prefix}_summary.json"
        actions_path = f"{save_prefix}_actions_dispatch.npz"

        daily_metrics_df.to_csv(daily_metrics_path, index=False)
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary_metrics, f, indent=2)

        gen_p_min_list = np.full((env.num_agents,), np.nan, dtype=np.float32)
        gen_p_max_list = np.full((env.num_agents,), np.nan, dtype=np.float32)
        for agent_index, agent_types in enumerate(env.agent_device_types):
            for device_index, device_type in zip(
                env.agent_device_indices[agent_index],
                agent_types,
                strict=True,
            ):
                if device_type != "gen":
                    continue
                gen_obj = env.all_device_instances[device_index]
                gen_p_min_list[agent_index] = float(
                    np.asarray(jnp.asarray(gen_obj.p_min)).reshape(-1)[0]
                )
                gen_p_max_list[agent_index] = float(
                    np.asarray(jnp.asarray(gen_obj.p_max)).reshape(-1)[0]
                )
                break

        np.savez_compressed(
            actions_path,
            raw_actions=raw_actions_arr,
            actual_power=actual_power_arr,
            aggregate_dispatch=aggregate_dispatch_arr,
            day_data_indices=np.asarray(day_indices, dtype=np.int32),
            daily_cost=daily_metrics_df["daily_cost"].to_numpy(dtype=np.float32),
            daily_global_vio=daily_metrics_df["daily_global_vio"].to_numpy(dtype=np.float32),
            daily_end_battery_vio=daily_metrics_df["daily_end_battery_vio"].to_numpy(dtype=np.float32),
            daily_end_hp_vio=daily_metrics_df["daily_end_hp_vio"].to_numpy(dtype=np.float32),
            daily_end_total_vio=daily_metrics_df["daily_end_total_vio"].to_numpy(dtype=np.float32),
            end_soc=end_soc_arr,
            end_indoor_temp=end_indoor_temp_arr,
            end_gen_p=end_gen_p_arr,
            soc_hist=soc_hist_arr,
            indoor_temp_hist=indoor_temp_hist_arr,
            gen_p_hist=gen_p_hist_arr,
            demand_hist=demand_hist_arr,
            solar_hist=solar_hist_arr,
            p_imp_hist=p_imp_hist_arr,
            p_exp_hist=p_exp_hist_arr,
            substation_power_hist=substation_power_hist_arr,
            v_min_A_hist=v_min_A_hist_arr,
            v_max_A_hist=v_max_A_hist_arr,
            v_min_B_hist=v_min_B_hist_arr,
            v_max_B_hist=v_max_B_hist_arr,
            v_min_C_hist=v_min_C_hist_arr,
            v_max_C_hist=v_max_C_hist_arr,
            agent_types=np.asarray(env.agent_types_list, dtype="<U64"),
            capacity_list=np.asarray(env.capacity_list, dtype=np.float32),
            max_power_list=np.asarray(env.max_power_list, dtype=np.float32),
            hp_setpoint_list=np.asarray(env.hp_setpoint_list, dtype=np.float32),
            hp_deadband_list=np.asarray(env.hp_deadband_list, dtype=np.float32),
            gen_p_min_list=gen_p_min_list,
            gen_p_max_list=gen_p_max_list,
            network_v_min=np.asarray(getattr(env.network, "v_min", 0.97), dtype=np.float32),
            network_v_max=np.asarray(getattr(env.network, "v_max", 1.03), dtype=np.float32),
            global_constraint_name=np.asarray(primary_global_constraint_name, dtype="<U32"),
            global_constraint_names=np.asarray(global_constraint_names, dtype="<U64"),
            global_constraint_original_keys=np.asarray(global_original_keys, dtype="<U64"),
        )

        output_files = {
            "daily_metrics_csv": daily_metrics_path,
            "summary_json": summary_path,
            "actions_npz": actions_path,
        }

    return {
        "summary_metrics": summary_metrics,
        "daily_metrics_df": daily_metrics_df,
        "raw_actions": raw_actions_arr,
        "actual_power": actual_power_arr,
        "aggregate_dispatch": aggregate_dispatch_arr,
        "end_soc": end_soc_arr,
        "end_indoor_temp": end_indoor_temp_arr,
        "end_gen_p": end_gen_p_arr,
        "soc_hist": soc_hist_arr,
        "indoor_temp_hist": indoor_temp_hist_arr,
        "gen_p_hist": gen_p_hist_arr,
        "demand_hist": demand_hist_arr,
        "solar_hist": solar_hist_arr,
        "p_imp_hist": p_imp_hist_arr,
        "p_exp_hist": p_exp_hist_arr,
        "substation_power_hist": substation_power_hist_arr,
        "v_min_A_hist": v_min_A_hist_arr,
        "v_max_A_hist": v_max_A_hist_arr,
        "v_min_B_hist": v_min_B_hist_arr,
        "v_max_B_hist": v_max_B_hist_arr,
        "v_min_C_hist": v_min_C_hist_arr,
        "v_max_C_hist": v_max_C_hist_arr,
        "global_constraint_name": primary_global_constraint_name,
        "output_files": output_files,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Stateful split-episode evaluation utility. "
            "Use run_stateful_evaluation(...) from your training script."
        )
    )
    parser.add_argument("--help-only", action="store_true", help="Print guidance and exit.")
    return parser


if __name__ == "__main__":
    _build_parser().parse_args()
    print(
        "This module is intended to be imported and called from training code.\n"
        "Use run_stateful_evaluation(env, action_fn, key, ...) for evaluation."
    )
