"""Matched policy replay, counterfactual power flows and dispatch figure."""

from contextlib import ExitStack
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
from scripts.learning import (
    ENVIRONMENTS,
    TITLES,
    BATTERIES,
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
    with ExitStack() as stack:
        if split == "validation":
            config = sageflex.load_config(bundle.path / "config.py")
            dataset = json.loads((bundle.path / "dataset.json").read_text())["dataset"]
            runtime = stack.enter_context(sageflex.build_experiment(
                config, purpose="training", data_path=dataset["local_path"],
                saved_split_episode_ids=dataset["split_episode_ids"],
            ))
        else:
            runtime = stack.enter_context(open_evaluation_runtime(bundle))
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
        power = np.stack([day["slack_power_kW"] for day in traces])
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


def plot_connections(ax, environment):
    """Show the common PCC, one IEEE13 network or three connected to Case30."""
    ax.set(xlim=(0, 62), ylim=(55, 0))
    ax.set_axis_off()
    ink, wire, site = "#203747", "#627989", "#177969"

    def label(x, y, text):
        ax.text(x, y, text, fontsize=6.7, color=ink, ha="center", va="center")

    def marker(x, y, size=3.7):
        ax.plot(x, y, "s", ms=size, color=site, mec="white", mew=0.45, zorder=6)

    def ieee13(x, top, scale, *, compact=False):
        # The same IEEE13 single-line diagram is used at both scales.
        nodes = {
            650: (0, 0), 632: (0, 10), 645: (-13, 10), 646: (-25, 10),
            633: (12, 10), 634: (25, 10), 671: (0, 27), 680: (0, 40),
            684: (-13, 27), 611: (-25, 27), 652: (-21, 37),
            692: (12, 27), 675: (25, 27),
        }
        # Compress the main trunk below the PCC in the middle panel.
        rows = {0: 19, 10: 26, 27: 35, 37: 43, 40: 44}
        xy = {
            bus: (x + scale * dx, top + scale * dy if compact else rows[dy])
            for bus, (dx, dy) in nodes.items()
        }
        paths = [(650, 632, 671, 680), (646, 645, 632, 633, 634),
                 (611, 684, 671, 692, 675), (684, 652)]
        for path in paths:
            ax.plot(*zip(*(xy[bus] for bus in path)), color=wire, lw=0.42 if compact else 0.75)
        ax.plot(*zip(*xy.values()), "o", mfc="white", mec=wire,
                ms=1.1 if compact else 2.5, mew=0.38 if compact else 0.6)
        if compact:
            marker(*xy[675], 2.4)
        else:
            # Transformer between buses 633 and 634.
            ax.plot([47, 52], [26, 26], color="white", lw=1)
            ax.plot([48.5, 50.5], [26, 26], "o", ms=4, mfc="none", mec=wire, mew=0.55)
            for bus in (632, 675, 680):
                marker(*xy[bus])

    def pcc():
        ax.plot(31, 7, "o", mec=ink, mfc="white", ms=9, mew=0.7, zorder=4)
        t = np.linspace(-np.pi, np.pi)
        ax.plot(31 + t, 7 - 1.4 * np.sin(t), lw=0.6, color=ink, zorder=5)
        ax.plot([31, 31], [11.5, 19], color=wire, lw=0.7)
        ax.plot(31, 19, "o", mfc="white", mec=ink, ms=3, mew=0.7, zorder=5)
        label(42, 19, "PCC")

    if environment == "hems":
        pcc()
        ax.plot([31, 31], [19, 27], color=wire, lw=0.7)
        ax.plot([7, 55], [27, 27], color=ink, lw=1.35)
        for x, name in zip((10, 31, 52), "ABC"):
            ax.plot([x, x], [27, 43], color=wire, lw=0.7)
            marker(x, 43)
            label(x, 51, name)
    elif environment == "distribution":
        ieee13(31, 3, 1)
        pcc()
        label(18, 30.5, "A (632)")
        label(52, 42, "B (675)")
        label(31, 51, "C (680)")
    else:
        from pypower.case30 import case30

        # Bus numbers index the drawing. Highlight the monitored branch 21–22.
        xy = np.array([
            (9, 7), (9, 14), (16, 3), (16, 10), (3, 20), (16, 17), (10, 24),
            (16, 24), (23, 21), (31, 17), (23, 25), (24, 6), (24, 2),
            (31, 2), (38, 6), (24, 11), (28, 11), (35, 10), (39, 14), (36, 17),
            (31, 24), (41, 24), (46, 6), (46, 17), (53, 17), (58, 12),
            (53, 23), (20, 28), (59, 23), (52, 29),
        ])
        branches = case30()["branch"][:, :2].astype(int) - 1
        ax.plot(*xy[branches].T, color=wire, lw=0.44)
        ax.plot(*xy[[21 - 1, 22 - 1]].T, color="#bd4937", lw=1.35)
        ax.plot(*xy.T, "o", mfc="white", mec=ink, mew=0.42, ms=1.65)
        for bus, name in zip((7, 21, 30), "ABC"):
            x, y = xy[bus - 1]
            ax.plot([x, x], [y, 34], color=wire, lw=0.52, ls=(0, (1.5, 1.5)), zorder=0)
            ieee13(x, 34, 0.29, compact=True)
            label(x, 51, f"{name} ({bus})")



@plt.rc_context()
def plot_dispatch(output, *, save_figure=True):
    """Compare both policies on the first test day and return the single-column figure."""
    from visualisation.paper_style import STYLE, place_panel, save_column

    plt.rcParams.update(STYLE)
    plt.rcParams.update({
        "font.size": 7.6, "axes.linewidth": 0.5, "xtick.labelsize": 7,
        "ytick.labelsize": 7, "axes.edgecolor": "#383838", "text.color": "#1b1b1b",
        "axes.unicode_minus": True,
    })
    width, height = 234, 324  # Points, with panel positions measured from the top left.
    fig = plt.figure(figsize=(width / 72, height / 72))
    hours = np.arange(25)
    grey, teal, limit_colour = "#727880", "#26796b", "#242424"
    dashed, dotted = (0, (3.4, 1.9)), (0, (1, 1.55))

    def label(left, top, text, **style):
        fig.text(left / width, 1 - top / height, text, ha="center", va="center", **style)

    def panel(left, top, w, h, limits, ticks, *, show_time=False):
        ax = fig.add_axes([0, 0, 1, 1])
        place_panel(ax, left, top, w, h)
        ax.set(xlim=(0, 24), xticks=(0, 6, 12, 18, 24), ylim=limits, yticks=ticks)
        ax.tick_params(width=0.45, length=1.8, pad=1.4, labelbottom=show_time)
        return ax

    def plot_trace(ax, samples, with_penalty, linewidth=0.83):
        ax.stairs(
            samples, hours, baseline=None, color=teal if with_penalty else grey,
            linewidth=linewidth if with_penalty else 0.93 * linewidth,
            linestyle="-" if with_penalty else dashed, zorder=3 if with_penalty else 4,
        )

    def shade_excess(ax, excess, limit):
        ax.stairs(
            excess, hours, baseline=limit, fill=True, facecolor="#c65252",
            edgecolor="none", alpha=0.37, zorder=1,
        )

    def plot_range(ax, low, high, with_penalty, linewidth):
        ax.stairs(
            high, hours, baseline=low, fill=True, facecolor=teal if with_penalty else grey,
            alpha=0.08, edgecolor="none",
        )
        for edge in (low, high):
            plot_trace(ax, edge, with_penalty, linewidth)

    def plot_limits(ax, *limits):
        for limit in limits:
            ax.axhline(limit, color=limit_colour, lw=0.6, ls=dotted, zorder=5)

    tariff = panel(32, 4, 197, 26, (0, 0.46), (0.2, 0.4), show_time=True)
    with np.load(output / "hems_limited.npz") as prices:
        for name, colour in (("import", "#222222"), ("export", grey)):
            tariff.stairs(
                prices[f"{name}_price_GBP_per_kWh"][:, 0], hours,
                baseline=None, color=colour, lw=0.88,
            )
    tariff.text(10.9, 0.208, "Import", ha="center", va="bottom", color="#222222")
    tariff.text(18.95, 0.18, "Export", ha="center", va="top", color="#626973")
    tariff.set_ylabel("GBP/kWh", labelpad=1, fontsize=7.3)
    fig.legend(
        [Line2D([], [], lw=1, color=teal),
         Line2D([], [], lw=0.95, color=grey, ls=dashed),
         Line2D([], [], lw=0.7, color=limit_colour, ls=dotted)],
        ["With grid penalty", "Without grid penalty", "Grid limits"],
        ncol=3, loc="center", bbox_to_anchor=(0.5, 1 - 48 / height),
        borderaxespad=0, frameon=False, handlelength=1.65, columnspacing=1.25,
        handletextpad=0.46, fontsize=7.6,
    )

    label(5, 165, "Battery power (kW)", rotation=90, fontsize=7.6)
    network_titles = ("Total PCC power (kW)", "Phase voltage (pu)", "Current / limit (%)")
    for column, (environment, title) in enumerate(zip(ENVIRONMENTS, TITLES)):
        left = 34 + 71 * column
        centre = left + 26.5
        label(centre, 61, title, weight="bold", fontsize=7.7)
        connections = fig.add_axes([0, 0, 1, 1])
        place_panel(connections, centre - 31, 66, 62, 55)
        plot_connections(connections, environment)
        label(centre, 216, network_titles[column], fontsize=7.35)
        with (
            np.load(output / f"{environment}_ignored.npz") as ignored,
            np.load(output / f"{environment}_limited.npz") as limited,
        ):
            policies = ((False, ignored), (True, limited))
            for row, battery in enumerate(BATTERIES):
                top = 125 + 29 * row
                ax = panel(left, top, 53, 22, (-320, 320), (-250, 0, 250))
                ax.tick_params(labelleft=column == 0)
                ax.axhline(0, color="#b7b7b7", lw=0.44)
                if column == 0:
                    label(13, top + 11, "ABC"[row], weight="bold")
                for with_penalty, trace in policies:
                    plot_trace(ax, trace["device_action_power_kW"][:, battery], with_penalty)

            if environment == "hems":
                ax = panel(left, 226, 53, 74, (-1550, 1180), (-1500, -600, 0, 800), show_time=True)
                for with_penalty, trace in policies:
                    # The paper's ec4c6cd archive predates the slack field name.
                    key = "slack_power_kW" if "slack_power_kW" in trace else "substation_power_kW"
                    power = trace[key]
                    shade_excess(ax, np.minimum(power, -600), -600)
                    shade_excess(ax, np.maximum(power, 800), 800)
                    plot_trace(ax, power, with_penalty)
                plot_limits(ax, -600, 800)
            elif environment == "distribution":
                for row, phase in enumerate("ABC"):
                    ax = panel(
                        left, 226 + 26 * row, 53, 22, (0.916, 1.084), (0.95, 1.05),
                        show_time=row == 2,
                    )
                    ax.tick_params(axis="y", labelsize=6.4)
                    ax.text(
                        -0.168, 0.5, phase, va="center", ha="center",
                        transform=ax.transAxes, fontsize=6.5, weight="bold",
                    )
                    for with_penalty, trace in policies:
                        low = trace[f"v_min_{phase}_pu"]
                        high = trace[f"v_max_{phase}_pu"]
                        shade_excess(ax, np.minimum(low, 0.95), 0.95)
                        shade_excess(ax, np.maximum(high, 1.05), 1.05)
                        plot_range(ax, low, high, with_penalty, 0.6)
                    plot_limits(ax, 0.95, 1.05)
            else:
                ax = panel(left, 226, 53, 74, (-5, 132), (0, 50, 100), show_time=True)
                for with_penalty, trace in policies:
                    loading = 100 * trace["transmission_line_loading"]
                    low, high = loading.min(axis=(1, 2)), loading.max(axis=(1, 2))
                    shade_excess(ax, np.maximum(high, 100), 100)
                    plot_range(ax, low, high, with_penalty, 0.83)
                plot_limits(ax, 100)

    label(131, 317, "Time (h)", fontsize=7.7)
    if save_figure:
        save_column(fig, output, "dispatch")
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
