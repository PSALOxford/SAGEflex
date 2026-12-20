"""Compare the first test day of two policies at the same initial charge."""

import matplotlib.pyplot as plt
import numpy as np

from sageflex.algorithm_tools.artifacts import RunBundle
from sageflex.evaluation.rollouts import iter_policy_rollouts
from sageflex.evaluation.runs import load_selected_policy, open_evaluation_runtime


def plot_response(off_run, on_run, target):
    """Show battery power by site and the physical quantity in the penalty."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 5), sharex=True, sharey="row", layout="constrained")
    hours = np.arange(25)
    for column, path in enumerate((off_run, on_run)):
        bundle = RunBundle.open(path)
        with open_evaluation_runtime(bundle) as runtime:
            env = runtime.environment
            policy, _, _ = load_selected_policy(bundle, runtime)
            days = iter_policy_rollouts(
                env, policy, evaluation_seed=1001, episode_indices=(0,), deterministic=True,
                initial_state_arrays=env.initial_state_arrays(use_random_perturbation=False),
            )
            trace = next(days).telemetry

        battery, grid = axes[:, column]
        battery.set_title(("Penalty off", "Penalty on")[column])
        battery.axhline(0, color="0.7", lw=0.8)
        for site, power, colour in zip("ABC", trace["agent_action_power_kW"].T,
                                        ("#147a70", "#aa5371", "#39699e")):
            battery.stairs(power, hours, baseline=None, color=colour, label=site, lw=1.8)
        if target == "substation":
            low = high = trace["substation_power_kW"]
            bounds = (-600, 800)
            label = "PCC import (kW)"
        elif target == "voltage":
            low = np.min([trace[f"v_min_{p}_pu"] for p in "ABC"], axis=0)
            high = np.max([trace[f"v_max_{p}_pu"] for p in "ABC"], axis=0)
            bounds = (0.95, 1.05)
            label = "Feeder voltage (pu)"
        else:
            current = trace["transmission_line_current_A"][:, 28]
            low, high = current.min(axis=1), current.max(axis=1)
            bounds = (None, 98)
            label = "Line 21–22 current (A)"
        if target != "substation":
            grid.stairs(high, hours, baseline=low, fill=True, color="#c8dce9")
            grid.stairs(low, hours, baseline=None, color="#39699e")
        grid.stairs(high, hours, baseline=None, color="#183b56")
        for limit, values, clip in zip(bounds, (low, high), (np.minimum, np.maximum)):
            if limit is None:
                continue
            grid.axhline(limit, color="0.3", ls="--", lw=1)
            excess = clip(values, limit)
            grid.stairs(excess, hours, baseline=limit, color="#d74436", fill=True, alpha=0.8)
            outside = excess != limit
            grid.scatter(np.flatnonzero(outside) + 0.5, values[outside], s=10, color="#b02215", zorder=4)
        grid.use_sticky_edges = False
        grid.margins(y=0.08)
        grid.set(xlabel="Hour", xlim=(0, 24), xticks=range(0, 25, 4))
    axes[0, 0].set_ylabel("Battery power (kW)")
    axes[1, 0].set_ylabel(label)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=3, frameon=False)
    return fig
