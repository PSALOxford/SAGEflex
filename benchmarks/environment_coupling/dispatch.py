"""Matched policy replay, counterfactual power flows and dispatch figure."""

from dataclasses import asdict
from functools import partial
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import sageflex
from sageflex.algorithm_tools.artifacts import RunBundle
from sageflex.evaluation.rollouts import iter_policy_records, scan_policy_episode
from sageflex.evaluation.runs import open_evaluation_runtime, load_selected_policy
from benchmarks.environment_coupling.learning import (
    ENVIRONMENTS,
    TITLES,
    COLORS,
    BATTERIES,
    save,
)


def record_step(previous, state, time_step, actions, telemetry):
    return dict(
        **telemetry,
        command=actions,
        agent_violations=time_step.constraints.normalised_agent_violations,
        raw_violations=time_step.constraints.raw_global_violations,
        normalized_violations=time_step.constraints.normalised_global_violations,
    )


def flatten_record(record):
    return {
        key if not isinstance(values, dict) else f"{key}_{name}": array
        for key, values in record.items()
        for name, array in (
            values.items() if isinstance(values, dict) else [("", values)]
        )
    }


def remove_action(agent, *, env, previous, actions):
    # Keep the learned pre-action state and every other command.
    devices = env.device_step(previous, actions.at[agent].set(0.0))
    meters = env.aggregate_agent_metrics(previous, devices.buffers)
    reactive = env.mapping.sum_device_values_to_agents(
        env.device_q_over_p * devices.buffers.net_load_contributions
    )
    _, flow, _ = env.network_step(previous, meters.net_load, reactive)
    measurements = flow.measurements
    if hasattr(measurements, "transmission"):
        return dict(
            converged=flow.status.converged,
            current=measurements.transmission.line_current_A,
            bus_voltage=measurements.distribution.bus_voltage_pu,
            voltage=measurements.distribution.meter_voltage_pu,
        )
    return dict(
        converged=flow.status.converged,
        bus_voltage=measurements.bus_voltage_pu,
        voltage=measurements.meter_voltage_pu,
    )


def record_with_interventions(
    previous, state, time_step, actions, telemetry, *, env, include_grid
):
    trace = record_step(previous, state, time_step, actions, telemetry)
    if include_grid:
        trace["without_action"] = jax.vmap(
            partial(remove_action, env=env, previous=previous, actions=actions)
        )(jnp.arange(3))
    return trace


def replay_validation(profiles, *, env, policy, initial, record_step, include_grid):
    key = jax.random.PRNGKey(1001)
    first = jax.tree.map(lambda array: array[..., 0], profiles)
    state, time_step = env.reset_env(key, first, initial)
    _, (_, trace) = scan_policy_episode(
        env,
        policy,
        state,
        time_step,
        policy.initial_state(()),
        key,
        key,
        profiles,
        deterministic=True,
        record_step=record_step,
        include_grid_telemetry=include_grid,
    )
    return trace


def evaluate(run_directory, output, split="test"):
    """Retain all held-out days and the physical effect of each battery command."""
    output.mkdir(parents=True, exist_ok=True)
    if split == "test":
        evaluation = sageflex.evaluate(
            run_directory, evaluation_seeds=(1001,), nominal_reset=True
        )
        (output / "evaluation.json").write_text(
            json.dumps(asdict(evaluation), indent=2) + "\n"
        )
    bundle = RunBundle.open(run_directory)
    context = (
        sageflex.build_experiment(
            sageflex.load_config(bundle.path / "config.py"), purpose="training"
        )
        if split == "validation"
        else open_evaluation_runtime(bundle)
    )
    with context as runtime:
        env = runtime.environment
        policy, _, _ = load_selected_policy(bundle, runtime)
        include_grid = runtime.config.environment.__name__ != "HEMS"
        recorder = partial(
            record_with_interventions, env=env, include_grid=include_grid
        )
        initial = env.initial_state_arrays(use_random_perturbation=False)
        if split == "validation":
            replay = jax.jit(
                partial(
                    replay_validation,
                    env=env,
                    policy=policy,
                    initial=initial,
                    record_step=recorder,
                    include_grid=include_grid,
                )
            )
            for day in range(runtime.episode_provider.get_split_episode_count(split)):
                episode = runtime.episode_provider.get_episode(split=split, index=day)
                trace = jax.device_get(
                    replay(jax.tree.map(jnp.asarray, episode.profiles))
                )
                np.savez_compressed(
                    output / f"validation_{day:03d}.npz", **flatten_record(trace)
                )
            return
        days = tuple(range(runtime.episode_provider.get_split_episode_count("test")))
        for day, record in iter_policy_records(
            env,
            policy,
            evaluation_seed=1001,
            episode_indices=days,
            deterministic=True,
            record_step=recorder,
            initial_state_arrays=initial,
            include_grid_telemetry=include_grid,
        ):
            np.savez_compressed(
                output / f"test_{day:03d}.npz", **flatten_record(record)
            )
            print("Saved held-out day", day, flush=True)


def export_measurements(records, output, hems_records=None, coupled_records=None):
    """Retain the first test day, all-day summaries and recorded learning points."""
    summary = {}
    run_roots = dict(
        hems=hems_records or records,
        distribution=records,
        coupled=coupled_records or records,
    )
    for environment in ENVIRONMENTS:
        # Each on/off pair shares inputs and sampling; scenarios have distinct PV ratings.
        common_profiles = None
        common_training_days = None
        for mode in ("limited", "ignored"):
            name = f"{environment}_{mode}"
            run = Path(
                json.loads((run_roots[environment] / f"{name}.json").read_text())[
                    "run_directory"
                ]
            )
            trace_paths = sorted((run / "traces").glob("test_*.npz"))
            assert len(trace_paths) == 3, (name, len(trace_paths))
            traces = [dict(np.load(path)) for path in trace_paths]
            profiles = {
                key: np.stack([day[key] for day in traces])
                for key in (
                    "demand_kW",
                    "solar_kW",
                    "import_price_GBP_per_kWh",
                    "export_price_GBP_per_kWh",
                )
            }
            if common_profiles is None:
                common_profiles = profiles
            for key in profiles:
                np.testing.assert_array_equal(profiles[key], common_profiles[key])
            np.savez_compressed(output / f"{name}.npz", **traces[0])
            points = [
                json.loads(line)
                for line in (run / "metrics.jsonl").read_text().splitlines()
            ]
            receipts = [
                json.loads(path.read_text())
                for path in sorted((run / "episode_batches").glob("*.json"))
            ]
            assert len(receipts) == 300, name
            assert all(
                len(receipt["source_block_ids"]) == 500 for receipt in receipts
            ), name
            training_days = [
                {
                    key: receipt[key]
                    for key in (
                        "source_block_ids",
                        "key_data",
                        "key_rule",
                        "key_impl",
                        "update",
                        "episode_length",
                    )
                }
                for receipt in receipts
            ]
            if common_training_days is None:
                common_training_days = training_days
            assert training_days == common_training_days, name
            metrics = {
                "cost_GBP": float(
                    np.mean([day["agent_cost_GBP"].sum() for day in traces])
                ),
                "failed_steps": int(
                    sum(
                        np.count_nonzero(~day["network_solver_converged"])
                        for day in traces
                    )
                ),
                "terminal_deficit_kWh": float(
                    np.mean(
                        [
                            np.maximum(600.0 - day["soc_kWh"][-1, BATTERIES], 0).sum()
                            for day in traces
                        ]
                    )
                ),
                "terminal_energy_kWh": np.mean(
                    [day["soc_kWh"][-1, BATTERIES] for day in traces], axis=0
                ).tolist(),
            }
            for key in traces[0]:
                if key.startswith("normalized_violations_"):
                    metrics[key] = float(np.mean([day[key].sum() for day in traces]))
                elif key.startswith("agent_violations_"):
                    metrics[key] = float(
                        np.mean([day[key].sum(axis=0).mean() for day in traces])
                    )
            summary[name] = dict(
                run=str(run),
                selection=json.loads((run / "selection.json").read_text()),
                metadata=json.loads((run / "metadata.json").read_text()),
                learning=[
                    {key: point[key] for key in ("kind", "step", "metrics")}
                    for point in points
                    if point["kind"] == "train" or point.get("split") == "validation"
                ],
                test=metrics,
                daily=[
                    dict(
                        day=index,
                        cost_GBP=float(day["agent_cost_GBP"].sum()),
                        terminal_deficit_kWh=float(
                            np.maximum(600.0 - day["soc_kWh"][-1, BATTERIES], 0).sum()
                        ),
                        terminal_energy_kWh=day["soc_kWh"][-1, BATTERIES].tolist(),
                        failed_steps=int(
                            np.count_nonzero(~day["network_solver_converged"])
                        ),
                        worst_headroom=float(target_headroom(environment, [day]).min()),
                        normalized_violations={
                            key.removeprefix("normalized_violations_"): float(
                                day[key].sum()
                            )
                            for key in day
                            if key.startswith("normalized_violations_")
                        },
                    )
                    for index, day in enumerate(traces)
                ],
                trace_sha256={
                    path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in trace_paths
                },
            )
            if environment != "hems":
                assert all(
                    np.all(day["without_action_converged"]) for day in traces
                ), name
                if environment == "coupled":
                    summary[name]["action_removal"] = [
                        dict(
                            day=index,
                            hour=hour,
                            power_kW=day["device_action_power_kW"][
                                hour, BATTERIES
                            ].tolist(),
                            current_A=float(
                                day["transmission_line_current_A"][hour, 28].max()
                            ),
                            current_without_A_B_C=day["without_action_current"][
                                hour, :, 28
                            ]
                            .max(axis=-1)
                            .tolist(),
                        )
                        for index, day in enumerate(traces)
                        for hour in range(24)
                    ]
        on, off = (summary[f"{environment}_{mode}"] for mode in ("limited", "ignored"))
        on_traces = [
            dict(np.load(path))
            for path in sorted((Path(on["run"]) / "traces").glob("test_*.npz"))
        ]
        off_traces = [
            dict(np.load(path))
            for path in sorted((Path(off["run"]) / "traces").glob("test_*.npz"))
        ]
        on["mean_absolute_power_change_kW"] = np.mean(
            [
                np.abs(
                    a["device_action_power_kW"][:, BATTERIES]
                    - b["device_action_power_kW"][:, BATTERIES]
                )
                for a, b in zip(on_traces, off_traces)
            ],
            axis=(0, 1),
        ).tolist()
        power_change = np.stack(
            [
                a["device_action_power_kW"][:, BATTERIES]
                - b["device_action_power_kW"][:, BATTERIES]
                for a, b in zip(on_traces, off_traces)
            ]
        )
        margin_on, margin_off = [
            target_headroom(environment, traces) for traces in (on_traces, off_traces)
        ]
        violations = margin_off < 0
        on["paired_constraint_response"] = dict(
            off_violating_intervals=int(np.count_nonzero(violations)),
            on_violating_intervals=int(np.count_nonzero(margin_on < 0)),
            off_worst_headroom=float(margin_off.min()),
            on_worst_headroom=float(margin_on.min()),
            mean_headroom_change_at_off_violation=(
                float((margin_on - margin_off)[violations].mean())
                if violations.any()
                else None
            ),
            mean_power_change_kW_at_off_violation=(
                power_change[violations].mean(axis=0).tolist()
                if violations.any()
                else None
            ),
            intervals=[
                dict(
                    day=int(day),
                    hour=int(hour),
                    off_headroom=float(margin_off[day, hour]),
                    on_headroom=float(margin_on[day, hour]),
                    off_power_kW=off_traces[day]["device_action_power_kW"][
                        hour, BATTERIES
                    ].tolist(),
                    on_power_kW=on_traces[day]["device_action_power_kW"][
                        hour, BATTERIES
                    ].tolist(),
                )
                for day, hour in np.argwhere(violations)
            ],
        )
        print(environment, "on", on["test"], "off", off["test"], flush=True)
    (output / "measurements.json").write_text(json.dumps(summary, indent=2) + "\n")


def target_headroom(environment, traces):
    """Smallest target-grid headroom per interval; negative means violation."""
    if environment == "hems":
        power = np.stack([day["substation_power_kW"] for day in traces])
        return np.minimum(800 - power, 600 + power)
    if environment == "distribution":
        low = np.stack(
            [
                np.min([day[f"v_min_{phase}_pu"] for phase in "ABC"], axis=0)
                for day in traces
            ]
        )
        high = np.stack(
            [
                np.max([day[f"v_max_{phase}_pu"] for phase in "ABC"], axis=0)
                for day in traces
            ]
        )
        return np.minimum(low - 0.95, 1.05 - high)
    loading = np.stack([day["transmission_line_loading"] for day in traces])
    return 1 - loading.max(axis=(-1, -2))


@plt.rc_context()
def plot_dispatch(output, *, save_figure=True):
    from benchmarks.paper_style import STYLE

    plt.rcParams.update(STYLE)
    # LaTeX scales this 6.5-inch figure to 5.5 inches beside a 10-point caption.
    for setting in ("font.size", "axes.labelsize", "axes.titlesize", "xtick.labelsize",
                    "ytick.labelsize", "legend.fontsize", "legend.title_fontsize"):
        plt.rcParams[setting] = 10.6
    fig = plt.figure(figsize=(6.5, 8.8), layout="constrained")
    grid = fig.add_gridspec(8, 3, height_ratios=(0.65, 0.22, 1, 1, 1, 0.38, 1.18, 1.18))
    boundaries = np.arange(25)
    tariff = fig.add_subplot(grid[0, :])
    first = np.load(output / "hems_limited.npz")
    tariff.stairs(
        first["import_price_GBP_per_kWh"][:, 0],
        boundaries,
        baseline=None,
        color="#303030",
        label="Import",
    )
    tariff.stairs(
        first["export_price_GBP_per_kWh"][:, 0],
        boundaries,
        baseline=None,
        linestyle="--",
        color="#888888",
        label="Export",
    )
    tariff.set(ylabel="GBP/kWh", xlim=(0, 24), xticks=(0, 6, 12, 18, 24))
    tariff.legend(frameon=False, ncols=2, loc="upper left")
    axes = np.array(
        [[fig.add_subplot(grid[row, col]) for col in range(3)] for row in (2, 3, 4, 6, 7)]
    )
    for column, (environment, title) in enumerate(zip(ENVIRONMENTS, TITLES)):
        for mode, style, color in (
            ("limited", "-", "#438679"),
            ("ignored", "--", "#777777"),
        ):
            trace = np.load(output / f"{environment}_{mode}.npz")
            for battery in range(3):
                ax = axes[battery, column]
                ax.stairs(
                    trace["device_action_power_kW"][:, BATTERIES[battery]],
                    boundaries,
                    baseline=None,
                    linestyle=style,
                    color=color,
                )
                ax.set_ylim(-315, 315)
        for row, mode in ((3, "ignored"), (4, "limited")):
            trace = np.load(output / f"{environment}_{mode}.npz")
            ax = axes[row, column]
            ax.set_title(
                "Without grid penalty" if mode == "ignored" else "With grid penalty",
                pad=3,
            )
            if environment == "hems":
                power = trace["substation_power_kW"]
                for excess, limit in ((np.minimum(power, -600), -600),
                                      (np.maximum(power, 800), 800)):
                    ax.stairs(
                        excess, boundaries, baseline=limit, fill=True,
                        color="#AE5068", alpha=0.3,
                    )
                ax.stairs(power, boundaries, baseline=None, color="#5E6B7C")
                for limit in (-600, 800):
                    ax.axhline(limit, color="#777777", linestyle="--", linewidth=0.8)
                ax.set(
                    ylim=(-1550, 1250),
                    yticks=(-1500, -600, 0, 800),
                    ylabel="PCC power (kW)",
                )
            elif environment == "distribution":
                for phase, color in zip("ABC", COLORS):
                    low, high = trace[f"v_min_{phase}_pu"], trace[f"v_max_{phase}_pu"]
                    ax.stairs(
                        high,
                        boundaries,
                        baseline=low,
                        fill=True,
                        color=color,
                        alpha=0.12,
                    )
                    ax.stairs(
                        low, boundaries, baseline=None, color=color, linewidth=0.85
                    )
                    ax.stairs(
                        high,
                        boundaries,
                        baseline=None,
                        color=color,
                        linewidth=0.85,
                        label=f"Phase {phase}",
                    )
                highest = np.max(
                    [trace[f"v_max_{phase}_pu"] for phase in "ABC"], axis=0
                )
                lowest = np.min([trace[f"v_min_{phase}_pu"] for phase in "ABC"], axis=0)
                ax.stairs(
                    np.maximum(highest, 1.05),
                    boundaries,
                    baseline=1.05,
                    fill=True,
                    color="#AE5068",
                    alpha=0.3,
                )
                ax.stairs(
                    np.minimum(lowest, 0.95),
                    boundaries,
                    baseline=0.95,
                    fill=True,
                    color="#AE5068",
                    alpha=0.3,
                )
                for limit in (0.95, 1.05):
                    ax.axhline(limit, color="#777777", linestyle="--", linewidth=0.8)
                ax.text(
                    0.98,
                    0.92,
                    f"{lowest.min():.4f}–{highest.max():.4f}",
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                    color=(
                        "#AE5068"
                        if highest.max() > 1.05 or lowest.min() < 0.95
                        else "#333333"
                    ),
                )
                ax.set(
                    ylim=(0.915, 1.115),
                    yticks=(0.95, 1.0, 1.05, 1.1),
                    ylabel="Voltage (pu)",
                )
            else:
                loading = 100 * trace["transmission_line_loading"]
                low, high = loading.min(axis=(1, 2)), loading.max(axis=(1, 2))
                ax.stairs(
                    high,
                    boundaries,
                    baseline=low,
                    fill=True,
                    color="#507FAF",
                    alpha=0.16,
                )
                ax.stairs(
                    low, boundaries, baseline=None, color="#507FAF", linewidth=0.85
                )
                ax.stairs(
                    high,
                    boundaries,
                    baseline=None,
                    color="#507FAF",
                    linewidth=0.85,
                    label="Line ends",
                )
                ax.stairs(
                    np.maximum(high, 100),
                    boundaries,
                    baseline=100,
                    fill=True,
                    color="#AE5068",
                    alpha=0.3,
                )
                ax.axhline(100, color="#777777", linestyle="--", linewidth=0.8)
                ax.text(
                    0.03,
                    0.08,
                    f"max {high.max():.2f}%",
                    transform=ax.transAxes,
                    ha="left",
                    va="bottom",
                    color="#AE5068" if high.max() > 100 else "#333333",
                )
                ax.set(
                    ylim=(-5, 145), yticks=(0, 50, 100), ylabel="Current / limit (%)"
                )
        locations = (
            ("Common PCC",) * 3,
            ("632-A (upstream)", "675-A (downstream)", "680-A (downstream)"),
            ("Case30 bus 7", "Case30 bus 21", "Case30 bus 30"),
        )[column]
        for row, location in enumerate(locations):
            heading = f"{title}\n{location}" if row == 0 else location
            axes[row, column].set_title(heading, pad=3)
        for row in range(5):
            if row < 3:
                axes[row, column].axhline(0, color="#999999", linewidth=0.65)
            axes[row, column].set(xlim=(0, 24), xticks=(0, 6, 12, 18, 24))
            if row < 4:
                axes[row, column].tick_params(labelbottom=False)
            if column == 0 and row < 3:
                axes[row, column].set_ylabel(f"Battery {'ABC'[row]} (kW)")
        axes[4, column].set_xlabel("Time (h)")
        network_key = fig.add_subplot(grid[5, column])
        network_key.set_axis_off()
        if column == 0:
            handles = [Line2D([], [], color="#777777", linestyle="--")]
            labels = ["Substation limits"]
        else:
            handles, labels = axes[4, column].get_legend_handles_labels()
            if column == 1:
                labels = ["A", "B", "C"]
        network_key.legend(
            handles, labels, loc="center", ncols=len(labels), frameon=False,
            title="Voltage phase" if column == 1 else None,
            handlelength=1, columnspacing=0.55,
        )
    battery_key = fig.add_subplot(grid[1, :])
    battery_key.set_axis_off()
    battery_key.legend(
        [Line2D([], [], color="#438679"), Line2D([], [], color="#777777", linestyle="--")],
        ["With grid penalty", "Without grid penalty"],
        loc="center", ncols=2, frameon=False,
    )
    if save_figure:
        save(fig, output, "dispatch")
    return fig


def screen_step(command, profiles, *, env, key, initial, coupled):
    state, _ = env.reset_env(key, profiles, initial)
    transition = env.step_env(key, state, command, profiles)
    flow = transition.telemetry_context.power_flow_output
    measured = flow.measurements
    distribution = measured.distribution if coupled else measured
    signals = dict(
        converged=flow.status.converged,
        voltage=distribution.bus_voltage_pu,
        meter_voltage=distribution.meter_voltage_pu,
    )
    if coupled:
        signals["current"] = measured.transmission.line_current_A
        signals["transmission_voltage"] = measured.transmission.bus_voltage_pu
    return signals


def screen(config_path, output):
    config = sageflex.load_config(config_path)
    output.mkdir(parents=True, exist_ok=True)
    with sageflex.build_experiment(config, purpose="training") as runtime:
        env = runtime.environment
        key = jax.random.PRNGKey(1001)
        initial = env.initial_state_arrays(use_random_perturbation=False)
        coupled = hasattr(env.network, "transmission")
        # One-hour interventions from the same half-full battery states.
        commands = jnp.asarray(
            [
                [0.0, 0.0, 0.0],
                [0.0, -0.8, 0.8],
                [0.0, 0.8, -0.8],
                [0.8, 0.8, 0.8],
                [-0.8, -0.8, -0.8],
            ]
            + [list(sign * 0.05 * np.eye(3)[i]) for i in range(3) for sign in (1, -1)],
            dtype=jnp.float32,
        )

        response = jax.jit(
            jax.vmap(
                partial(
                    screen_step, env=env, key=key, initial=initial, coupled=coupled
                ),
                in_axes=(0, None),
            )
        )

        days = []
        for day in range(runtime.episode_provider.get_split_episode_count("train")):
            episode = runtime.episode_provider.get_episode(split="train", index=day)
            hours = [
                jax.device_get(
                    response(commands, jax.tree.map(jnp.asarray, episode.step(hour)))
                )
                for hour in range(config.episode_length)
            ]
            days.append(jax.tree.map(lambda *arrays: np.stack(arrays), *hours))
        traces = jax.tree.map(lambda *arrays: np.stack(arrays), *days)
        np.savez_compressed(output / "responses.npz", **traces, commands=commands)
        print(
            "All training/intervention solves converged:",
            bool(np.all(traces["converged"])),
            flush=True,
        )
        print(
            "Zero-battery maximum voltage:",
            np.max(traces["voltage"][:, :, 0]),
            flush=True,
        )
        sensitivity = (
            traces["meter_voltage"][:, :, 5::2] - traces["meter_voltage"][:, :, 6::2]
        ) / 30.0
        print(
            "Noon dV/dP, command rows, meter columns:", sensitivity[0, 12], flush=True
        )
        if coupled:
            network = env.network.transmission
            branches = np.stack(
                [
                    np.asarray(network.bus_ids)[np.asarray(index)]
                    for index in (network.branch_from, network.branch_to)
                ],
                axis=-1,
            )
            np.savez(
                output / "branches.npz",
                buses=branches,
                limits_A=network.line_current_limits_A,
            )
            current = traces["current"].max(axis=-1)
            derivative = (current[:, :, 5::2] - current[:, :, 6::2]) / 30.0
            candidates = []
            for branch, buses in enumerate(branches):
                for hour in (8, 12, 17, 19, 21):
                    effect = derivative[0, hour, :, branch]
                    if effect.min() < -0.005 and effect.max() > 0.005:
                        entry = dict(
                            branch=branch,
                            buses=buses.tolist(),
                            hour=hour,
                            baseline_A=float(current[0, hour, 0, branch]),
                            amperes_per_kW=effect.tolist(),
                            reverse_pair_A=current[0, hour, 1:3, branch].tolist(),
                        )
                        candidates.append(entry)
                        print(entry, flush=True)
            (output / "opposite-responses.json").write_text(
                json.dumps(candidates, indent=2) + "\n"
            )
