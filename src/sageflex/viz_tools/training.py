"""Plot cost-reporting training runs and primal-dual metric histories."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np

from sageflex.algorithm_tools.artifacts import (
    MetricRecord,
    file_sha256,
    read_metrics,
    resolve_run_artifact,
)
from sageflex.evaluation.runs import read_latest_evaluation


@dataclass(frozen=True, slots=True)
class _EvaluationCostSeries:
    """Host arrays for one validation-selected learning report."""

    validation_steps: np.ndarray
    validation_costs: np.ndarray
    validation_returns: np.ndarray
    validation_worst_violations: np.ndarray
    selected_step: int
    selected_cost: float
    selected_return: float
    selected_worst_violation: float
    test_steps: np.ndarray
    test_costs: np.ndarray
    test_returns: np.ndarray
    test_violations: np.ndarray


def _evaluation_cost_series(
    records: Sequence[MetricRecord], selected_step: int
) -> _EvaluationCostSeries:
    validation_records = tuple(
        record
        for record in records
        if record.kind == "evaluation" and record.split == "validation"
    )
    test_records = tuple(
        record
        for record in records
        if record.kind == "evaluation" and record.split == "test"
    )
    records_by_step: dict[int, list[MetricRecord]] = {}
    for record in validation_records:
        step_records = records_by_step.setdefault(record.step, [])
        if any(existing.seed == record.seed for existing in step_records):
            raise ValueError(
                "Run metrics contain duplicate validation records for "
                f"step {record.step}, seed {record.seed}."
            )
        step_records.append(record)
    if selected_step not in records_by_step:
        raise ValueError(
            "Run metrics contain no validation records at the selected "
            f"checkpoint step {selected_step}."
        )
    if not test_records:
        raise ValueError("Run metrics contain no untouched test evaluation.")

    # Aggregate once in host precision. Selection checks use these float64
    # values; only the plotted series is converted to float32 below.
    ordered_steps = tuple(sorted(records_by_step))
    validation_steps = np.asarray(ordered_steps, dtype=np.int32)
    validation_costs = np.asarray(
        [
            np.mean(
                [
                    record.metrics["economic_cost_mean"]
                    for record in records_by_step[step]
                ]
            )
            for step in ordered_steps
        ],
        dtype=np.float64,
    )
    validation_return_presence = tuple(
        "episode_return_mean" in record.metrics for record in validation_records
    )
    if any(validation_return_presence) and not all(validation_return_presence):
        raise ValueError(
            "Validation metrics inconsistently record episode_return_mean."
        )
    if all(validation_return_presence):
        validation_returns = np.asarray(
            [
                np.mean(
                    [
                        record.metrics["episode_return_mean"]
                        for record in records_by_step[step]
                    ]
                )
                for step in ordered_steps
            ],
            dtype=np.float64,
        )
    else:
        validation_returns = np.full(
            validation_steps.shape,
            np.nan,
            dtype=np.float64,
        )
    validation_worst_violations = np.asarray(
        [
            np.max(
                [
                    record.metrics["normalized_constraint_violation_mean"]
                    for record in records_by_step[step]
                ]
            )
            for step in ordered_steps
        ],
        dtype=np.float64,
    )
    test_costs = np.asarray(
        [record.metrics["economic_cost_mean"] for record in test_records],
        dtype=np.float32,
    )
    test_return_presence = tuple(
        "episode_return_mean" in record.metrics for record in test_records
    )
    if any(test_return_presence) and not all(test_return_presence):
        raise ValueError("Test metrics inconsistently record episode_return_mean.")
    if all(test_return_presence):
        test_returns = np.asarray(
            [record.metrics["episode_return_mean"] for record in test_records],
            dtype=np.float32,
        )
    else:
        test_returns = np.full(test_costs.shape, np.nan, dtype=np.float32)
    test_violations = np.asarray(
        [
            record.metrics["normalized_constraint_violation_mean"]
            for record in test_records
        ],
        dtype=np.float32,
    )
    # Test records describe when evaluation ran. The policy itself came from
    # selected_step, so every test point belongs at that checkpoint on the plot.
    test_steps = np.full(test_costs.shape, selected_step, dtype=np.int32)
    selected_index = ordered_steps.index(selected_step)
    return _EvaluationCostSeries(
        validation_steps=validation_steps,
        validation_costs=validation_costs.astype(np.float32),
        validation_returns=validation_returns.astype(np.float32),
        validation_worst_violations=validation_worst_violations.astype(np.float32),
        selected_step=selected_step,
        selected_cost=float(validation_costs[selected_index]),
        selected_return=float(validation_returns[selected_index]),
        selected_worst_violation=float(validation_worst_violations[selected_index]),
        test_steps=test_steps,
        test_costs=test_costs,
        test_returns=test_returns,
        test_violations=test_violations,
    )


def _constraint_frequency(record: MetricRecord, name: str) -> float:
    metric_names = (
        f"agent/{name}/frequency",
        f"global/{name}/frequency",
    )
    matches = [metric for metric in metric_names if metric in record.metrics]
    if len(matches) != 1:
        raise ValueError(
            f"Constraint {name!r} must have exactly one agent or global "
            "frequency metric."
        )
    return float(record.metrics[matches[0]])


def plot_run_costs(
    run_directory: str | Path,
    save_path: str | Path | None = None,
) -> Path:
    """Save training cost, validation selection and latest test performance.

    Parameters
    ----------
    run_directory : str or pathlib.Path
        Validation-selected run with training metrics, the recorded selected
        cost, and a completed test evaluation. Final-selection smoke runs are
        not supported; use ``plot_training_curves`` for those.
    save_path : str or pathlib.Path, optional
        Destination image. Defaults to ``learning.png`` in the run directory.

    Returns
    -------
    figure_path : pathlib.Path
        Path to the saved figure.

    Notes
    -----
    Reads existing metrics and selection/evaluation records; does not retrain
    or replay physics. Costs use GBP for built-in environments. Constraint
    bars show event frequencies. This is host-side Matplotlib code, not JAX.
    """
    run_path = Path(run_directory)
    output_path = run_path / "learning.png" if save_path is None else Path(save_path)
    records = read_metrics(run_path / "metrics.jsonl")
    train_records = tuple(record for record in records if record.kind == "train")
    if not train_records:
        raise ValueError(f"Run has no training metrics: {run_path}")

    # Host plotting arrays: steps int32 (N,), costs float32 (N,).
    train_steps = np.asarray([record.step for record in train_records], dtype=np.int32)
    train_costs = np.asarray(
        [record.metrics["cost"] for record in train_records], dtype=np.float32
    )
    selection = json.loads((run_path / "selection.json").read_text(encoding="utf-8"))
    if (
        selection.get("split") != "validation"
        or type(selection.get("step")) is not int
        or type(selection.get("economic_cost_mean")) not in {int, float}
        or not isinstance(selection.get("policy"), str)
        or not selection["policy"]
    ):
        raise ValueError(
            "Cost plot requires a validation-selected policy with recorded "
            "economic_cost_mean."
        )
    selected_step = selection["step"]
    latest_report = read_latest_evaluation(run_path)
    # Do not average different protocols/backends or count a repeated seed twice.
    records = tuple(
        record
        for record in records
        if record.split != "test"
        or record.evaluation_id == latest_report["evaluation_id"]
    )
    evaluation = _evaluation_cost_series(records, selected_step)
    if not np.isclose(selection["economic_cost_mean"], evaluation.selected_cost):
        raise ValueError(
            "selection.json economic_cost_mean does not match the selected metrics."
        )
    constraint_mode = selection.get("constraint_mode")
    if constraint_mode == "soft":
        if (
            selection.get("metric") != "episode_return_mean"
            or type(selection.get("score")) not in {int, float}
            or not np.isclose(selection["score"], evaluation.selected_return)
        ):
            raise ValueError(
                "Soft selection score does not match the selected validation return."
            )
    elif constraint_mode == "hard":
        if not np.isclose(
            selection.get("normalized_constraint_violation", np.nan),
            evaluation.selected_worst_violation,
        ):
            raise ValueError(
                "Hard selection evidence does not match the selected worst-seed "
                "constraint violation."
            )
    else:
        raise ValueError("selection.json constraint_mode must be 'soft' or 'hard'.")
    selected_policy = resolve_run_artifact(
        run_path,
        selection["policy"],
        label="Selected policy",
    )
    selected_policy_sha256 = file_sha256(selected_policy)

    metadata = json.loads((run_path / "metadata.json").read_text(encoding="utf-8"))
    environment_metadata = metadata.get("environment")
    if not isinstance(environment_metadata, dict):
        raise ValueError("metadata.json must contain environment metadata.")
    agent_constraint_names = environment_metadata.get("agent_constraint_names")
    global_constraint_names = environment_metadata.get("global_constraint_names")
    if not isinstance(agent_constraint_names, list) or not all(
        isinstance(name, str) and name for name in agent_constraint_names
    ):
        raise ValueError(
            "metadata.json environment.agent_constraint_names must be strings."
        )
    if not isinstance(global_constraint_names, list) or not all(
        isinstance(name, str) and name for name in global_constraint_names
    ):
        raise ValueError(
            "metadata.json environment.global_constraint_names must be strings."
        )
    constraint_names = (*agent_constraint_names, *global_constraint_names)
    selected_validation = tuple(
        record
        for record in records
        if record.kind == "evaluation"
        and record.split == "validation"
        and record.step == selected_step
    )
    test_records = tuple(
        record
        for record in records
        if record.kind == "evaluation" and record.split == "test"
    )
    protocol = latest_report["protocol"]
    if (
        protocol.get("selected_policy") != selection["policy"]
        or protocol.get("selected_policy_sha256") != selected_policy_sha256
    ):
        raise ValueError(
            "Test metrics were produced by a different selected policy artifact; "
            "run evaluation again before plotting."
        )
    # Host plotting arrays: frequencies float32 (C,), one per configured constraint.
    validation_frequencies = np.asarray(
        [
            np.mean(
                [_constraint_frequency(record, name) for record in selected_validation]
            )
            for name in constraint_names
        ],
        dtype=np.float32,
    )
    test_frequencies = np.asarray(
        [
            np.mean([_constraint_frequency(record, name) for record in test_records])
            for name in constraint_names
        ],
        dtype=np.float32,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 8.5))
    training_axis = axes[0, 0]
    selection_axis = axes[0, 1]
    cost_axis = axes[1, 0]
    constraint_axis = axes[1, 1]

    training_axis.plot(train_steps, train_costs, alpha=0.35, label="recorded cost")
    smoothing_window = min(5, train_costs.size)
    smoothing_kernel = np.full(
        smoothing_window,
        1.0 / smoothing_window,
        dtype=np.float32,
    )
    smoothed_costs = np.convolve(
        train_costs, smoothing_kernel, mode="valid"
    )  # float32 (N - W + 1,)
    training_axis.plot(
        train_steps[smoothing_window - 1 :],
        smoothed_costs,
        linewidth=2,
        label=f"{smoothing_window}-record mean",
    )
    training_axis.set_title("Training convergence")
    training_axis.set_xlabel("completed updates")
    training_axis.set_ylabel("economic cost (GBP)")
    training_axis.axvline(
        selected_step,
        color="tab:green",
        linestyle="--",
        linewidth=1.5,
        label=f"selected checkpoint ({selected_step})",
    )
    training_axis.legend()

    if constraint_mode == "soft":
        validation_selection_values = evaluation.validation_returns
        selected_value = evaluation.selected_return
        test_selection_values = evaluation.test_returns
        selection_title = "Validation selection — maximize episode return"
        selection_ylabel = "mean episode return"
    else:
        validation_selection_values = evaluation.validation_worst_violations
        selected_value = evaluation.selected_worst_violation
        test_selection_values = evaluation.test_violations
        selection_title = "Validation feasibility — minimize worst-seed violation"
        selection_ylabel = "normalized constraint violation"
        tolerance = selection.get("feasibility_tolerance")
        if type(tolerance) in {int, float}:
            selection_axis.axhline(
                tolerance,
                color="tab:red",
                linestyle=":",
                label=f"feasibility tolerance ({tolerance:g})",
            )
    selection_axis.scatter(
        evaluation.validation_steps,
        validation_selection_values,
        facecolors="none",
        edgecolors="tab:blue",
        label="validation candidates",
    )
    selection_axis.scatter(
        [evaluation.selected_step],
        [selected_value],
        color="tab:green",
        marker="*",
        s=130,
        label="selected validation",
    )
    selection_axis.scatter(
        evaluation.test_steps,
        test_selection_values,
        color="tab:orange",
        marker="x",
        s=60,
        label="untouched test",
    )
    selection_axis.set_title(selection_title)
    selection_axis.set_xlabel("checkpoint update")
    selection_axis.set_ylabel(selection_ylabel)
    selection_axis.legend()

    cost_axis.scatter(
        evaluation.validation_steps,
        evaluation.validation_costs,
        facecolors="none",
        edgecolors="tab:blue",
        label="validation candidates",
    )
    cost_axis.scatter(
        [evaluation.selected_step],
        [evaluation.selected_cost],
        color="tab:green",
        marker="*",
        s=130,
        label="cost of selected policy",
    )
    cost_axis.scatter(
        evaluation.test_steps,
        evaluation.test_costs,
        color="tab:orange",
        marker="x",
        s=60,
        label="untouched test",
    )
    cost_axis.set_title("Held-out economic-cost trade-off")
    cost_axis.set_xlabel("checkpoint update")
    cost_axis.set_ylabel("mean economic cost (GBP)")
    cost_axis.legend()

    constraint_positions = np.arange(len(constraint_names), dtype=np.float32)
    bar_width = np.float32(0.36)
    constraint_axis.bar(
        constraint_positions - bar_width / 2,
        validation_frequencies,
        width=bar_width,
        label="selected validation",
    )
    constraint_axis.bar(
        constraint_positions + bar_width / 2,
        test_frequencies,
        width=bar_width,
        label="untouched test",
    )
    constraint_axis.set_xticks(constraint_positions, constraint_names, rotation=25)
    largest_frequency = float(
        max(
            np.max(validation_frequencies, initial=0.0),
            np.max(test_frequencies, initial=0.0),
        )
    )
    frequency_limit = (
        1.0 if largest_frequency >= 0.8 else max(0.01, 1.25 * largest_frequency)
    )
    constraint_axis.set_ylim(0.0, frequency_limit)
    constraint_axis.set_title("Selected-policy constraint trade-off")
    constraint_axis.set_ylabel("violation frequency")
    constraint_axis.legend()

    for axis in axes.flat:
        axis.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    comparison_window = min(5, train_costs.size)
    initial_cost = float(np.mean(train_costs[:comparison_window]))
    final_cost = float(np.mean(train_costs[-comparison_window:]))
    print(
        f"Mean training cost over first/last {comparison_window} records: "
        f"{initial_cost:.3f} -> {final_cost:.3f} GBP"
    )
    print(f"Learning plot: {output_path}")
    return output_path


def plot_training_curves(
    history: dict[str, np.ndarray],
    save_path: str | Path,
    *,
    update_steps: Sequence[int] | np.ndarray | None = None,
) -> None:
    """Save a three-panel figure from recorded PPO metric arrays.

    Parameters
    ----------
    history : dict of str to array, shape (N_records,)
        Required keys are ``cost``, ``actor_loss``, ``critic_loss`` and
        ``entropy``. Optional ``vio_*``, ``lam_*`` and ``ratio`` keys add
        violation, multiplier and policy-ratio traces. Values retain their
        recorded scales; no physical-unit conversion is applied.
    save_path : str or pathlib.Path
        Image destination. Missing parent directories are created.
    update_steps : sequence of int, optional
        One completed-update count per record, normally its ``metrics.jsonl``
        step. Without this array the x-axis uses record indices, not learner
        update counts.

    Returns
    -------
    None
        Writes the figure and closes its Matplotlib object.

    Notes
    -----
    Runs on the host. Does not modify the supplied metric arrays or require a
    saved evaluation. See the evaluation guide for loading metric histories.
    """
    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    coordinates = (
        np.arange(len(history["cost"]))
        if update_steps is None
        else np.asarray(update_steps)
    )

    vio_keys = sorted(k for k in history if k.startswith("vio_"))
    lam_keys = sorted(k for k in history if k.startswith("lam_"))

    fig, axes = plt.subplots(3, 1, figsize=(10, 12), sharex=True)
    color_count = max(len(vio_keys), len(lam_keys), 1)
    cmap = plt.cm.tab10(np.linspace(0, 1, color_count))

    ax1 = axes[0]
    ax1.plot(coordinates, history["cost"], label="Economic Cost", color="blue")
    ax1.set_ylabel("Cost")
    ax1.legend(loc="upper left")
    ax1b = ax1.twinx()
    if vio_keys:
        for key, color in zip(vio_keys, cmap):
            ax1b.plot(
                coordinates,
                history[key],
                label=key.removeprefix("vio_"),
                linestyle="--",
                alpha=0.7,
                color=color,
            )
        ax1b.set_ylabel("Violation Magnitude")
        ax1b.legend(loc="upper right")
        ax1.set_title("Primal Metrics")
    else:
        ax1b.set_yticks([])
        ax1.set_title("Training Cost")

    ax2 = axes[1]
    if lam_keys:
        for key, color in zip(lam_keys, cmap):
            ax2.plot(
                coordinates,
                history[key],
                label=key.removeprefix("lam_"),
                color=color,
            )
        ax2.set_ylabel("Dual Value")
        ax2.set_title("Dual Variables")
        ax2.legend()
    else:
        if "ratio" in history:
            ax2.plot(
                coordinates, history["ratio"], label="Policy Ratio", color="purple"
            )
            ax2.legend()
        ax2.set_ylabel("Ratio")
        ax2.set_title("Policy Stability")

    ax3 = axes[2]
    ax3.plot(coordinates, history["actor_loss"], label="Actor Loss", color="blue")
    ax3.plot(coordinates, history["critic_loss"], label="Critic Loss", color="red")
    ax3b = ax3.twinx()
    ax3b.plot(
        coordinates,
        history["entropy"],
        label="Entropy",
        color="green",
        linestyle="--",
    )
    ax3.set_ylabel("Loss")
    ax3b.set_ylabel("Entropy")
    ax3.set_title("PPO Losses")
    ax3.legend(loc="upper left")
    ax3b.legend(loc="upper right")
    ax3.set_xlabel(
        "Completed updates" if update_steps is not None else "Metric record index"
    )

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close(fig)
    print(f"Training curves saved to {output_path}")
