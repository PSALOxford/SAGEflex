"""Plot cost-reporting training runs and primal-dual metric histories."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np

from sageflex.experiments.artifacts import (
    MetricRecord,
    fingerprint_json,
    read_metrics,
)


@dataclass(frozen=True, slots=True)
class _EvaluationCostSeries:
    """Host arrays for one validation-selected cost plot."""

    validation_steps: np.ndarray
    validation_costs: np.ndarray
    selected_step: int
    selected_cost: float
    test_steps: np.ndarray
    test_costs: np.ndarray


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
    selected_records = tuple(
        record for record in validation_records if record.step == selected_step
    )
    if len(selected_records) != 1:
        raise ValueError(
            "Run metrics must contain exactly one validation record at the "
            f"selected checkpoint step {selected_step}."
        )
    if not test_records:
        raise ValueError("Run metrics contain no untouched test evaluation.")

    selected_record = selected_records[0]
    # Host plotting arrays: steps int32 (N,), costs float32 (N,).
    validation_steps = np.asarray(
        [record.step for record in validation_records], dtype=np.int32
    )
    validation_costs = np.asarray(
        [record.metrics["economic_cost_mean"] for record in validation_records],
        dtype=np.float32,
    )
    test_costs = np.asarray(
        [record.metrics["economic_cost_mean"] for record in test_records],
        dtype=np.float32,
    )
    # Test records describe when evaluation ran. The policy itself came from
    # selected_step, so every test point belongs at that checkpoint on the plot.
    test_steps = np.full(test_costs.shape, selected_step, dtype=np.int32)
    return _EvaluationCostSeries(
        validation_steps=validation_steps,
        validation_costs=validation_costs,
        selected_step=selected_step,
        selected_cost=float(selected_record.metrics["economic_cost_mean"]),
        test_steps=test_steps,
        test_costs=test_costs,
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
    run_dir: str | Path,
    save_path: str | Path | None = None,
) -> Path:
    """Plot costs and constraints from a validation-selected run bundle."""
    run_path = Path(run_dir)
    output_path = (
        run_path / "learning.png" if save_path is None else Path(save_path)
    )
    records = read_metrics(run_path / "metrics.jsonl")
    train_records = tuple(record for record in records if record.kind == "train")
    if not train_records:
        raise ValueError(f"Run has no training metrics: {run_path}")

    # Host plotting arrays: steps int32 (N,), costs float32 (N,).
    train_steps = np.asarray(
        [record.step for record in train_records], dtype=np.int32
    )
    train_costs = np.asarray(
        [record.metrics["cost"] for record in train_records], dtype=np.float32
    )
    selection = json.loads(
        (run_path / "selection.json").read_text(encoding="utf-8")
    )
    if (
        selection.get("split") != "validation"
        or selection.get("metric") != "economic_cost_mean"
        or type(selection.get("step")) is not int
        or type(selection.get("score")) not in {int, float}
        or not isinstance(selection.get("policy"), str)
        or not selection["policy"]
    ):
        raise ValueError(
            "Cost plot requires a validation-selected economic_cost_mean policy."
        )
    selected_step = selection["step"]
    evaluation = _evaluation_cost_series(records, selected_step)
    if not np.isclose(selection["score"], evaluation.selected_cost):
        raise ValueError("selection.json score does not match the selected metrics.")
    selected_policy = (run_path / selection["policy"]).resolve()
    try:
        selected_policy.relative_to(run_path.resolve())
    except ValueError as error:
        raise ValueError("Selected policy resolves outside the run directory.") from error
    if not selected_policy.is_file():
        raise FileNotFoundError(f"Selected policy is missing: {selected_policy}")
    selected_policy_sha256 = hashlib.sha256(selected_policy.read_bytes()).hexdigest()

    resolved = json.loads(
        (run_path / "resolved_config.json").read_text(encoding="utf-8")
    )
    constraint_names = tuple(resolved["config"]["constraint_coeffs"])
    selected_validation = next(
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
    evaluation_ids = {record.evaluation_id for record in test_records}
    for evaluation_id in evaluation_ids:
        report = json.loads(
            (run_path / "evaluations" / f"{evaluation_id}.json").read_text(
                encoding="utf-8"
            )
        )
        protocol = report.get("protocol")
        if (
            report.get("evaluation_id") != evaluation_id
            or not isinstance(protocol, dict)
            or fingerprint_json(protocol) != evaluation_id
            or protocol.get("selected_policy") != selection["policy"]
            or protocol.get("selected_policy_sha256") != selected_policy_sha256
        ):
            raise ValueError(
                "Test metrics were produced by a different selected policy artifact; "
                "run evaluation again before plotting."
            )
    # Host plotting arrays: frequencies float32 (C,), one per configured constraint.
    validation_frequencies = np.asarray(
        [
            _constraint_frequency(selected_validation, name)
            for name in constraint_names
        ],
        dtype=np.float32,
    )
    test_frequencies = np.asarray(
        [
            np.mean(
                [_constraint_frequency(record, name) for record in test_records]
            )
            for name in constraint_names
        ],
        dtype=np.float32,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.0))
    axes[0].plot(train_steps, train_costs, alpha=0.35, label="recorded cost")
    smoothing_window = min(5, train_costs.size)
    smoothing_kernel = np.full(
        smoothing_window,
        1.0 / smoothing_window,
        dtype=np.float32,
    )
    smoothed_costs = np.convolve(
        train_costs, smoothing_kernel, mode="valid"
    )  # float32 (N - W + 1,)
    axes[0].plot(
        train_steps[smoothing_window - 1 :],
        smoothed_costs,
        linewidth=2,
        label=f"{smoothing_window}-record mean",
    )
    axes[0].set_title("Training convergence")
    axes[0].set_xlabel("completed updates")
    axes[0].set_ylabel("economic cost (GBP)")
    axes[0].axvline(
        selected_step,
        color="tab:green",
        linestyle="--",
        linewidth=1.5,
        label=f"selected checkpoint ({selected_step})",
    )
    axes[0].legend()

    axes[1].scatter(
        evaluation.validation_steps,
        evaluation.validation_costs,
        facecolors="none",
        edgecolors="tab:blue",
        label="validation candidates",
    )
    axes[1].scatter(
        [evaluation.selected_step],
        [evaluation.selected_cost],
        color="tab:green",
        marker="*",
        s=130,
        label="selected validation",
    )
    axes[1].scatter(
        evaluation.test_steps,
        evaluation.test_costs,
        color="tab:orange",
        marker="x",
        s=60,
        label="untouched test",
    )
    axes[1].set_title("Held-out policy evaluation")
    axes[1].set_xlabel("checkpoint update")
    axes[1].set_ylabel("mean economic cost (GBP)")
    axes[1].legend()

    constraint_positions = np.arange(len(constraint_names), dtype=np.float32)
    bar_width = np.float32(0.36)
    axes[2].bar(
        constraint_positions - bar_width / 2,
        validation_frequencies,
        width=bar_width,
        label="selected validation",
    )
    axes[2].bar(
        constraint_positions + bar_width / 2,
        test_frequencies,
        width=bar_width,
        label="untouched test",
    )
    axes[2].set_xticks(constraint_positions, constraint_names, rotation=25)
    axes[2].set_ylim(0.0, 1.0)
    axes[2].set_title("Selected-policy constraint trade-off")
    axes[2].set_ylabel("violation frequency")
    axes[2].legend()

    for axis in axes:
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
) -> None:
    """Save cost, constraint, dual, and PPO metric histories."""
    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    vio_keys = sorted(k for k in history if k.startswith("vio_"))
    lam_keys = sorted(k for k in history if k.startswith("lam_"))

    fig, axes = plt.subplots(3, 1, figsize=(10, 12), sharex=True)
    color_count = max(len(vio_keys), len(lam_keys), 1)
    cmap = plt.cm.tab10(np.linspace(0, 1, color_count))

    ax1 = axes[0]
    ax1.plot(history["cost"], label="Economic Cost", color="blue")
    ax1.set_ylabel("Cost")
    ax1.legend(loc="upper left")
    ax1b = ax1.twinx()
    if vio_keys:
        for key, color in zip(vio_keys, cmap):
            ax1b.plot(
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
            ax2.plot(history[key], label=key.removeprefix("lam_"), color=color)
        ax2.set_ylabel("Dual Value")
        ax2.set_title("Dual Variables")
        ax2.legend()
    else:
        if "ratio" in history:
            ax2.plot(history["ratio"], label="Policy Ratio", color="purple")
            ax2.legend()
        ax2.set_ylabel("Ratio")
        ax2.set_title("Policy Stability")

    ax3 = axes[2]
    ax3.plot(history["actor_loss"], label="Actor Loss", color="blue")
    ax3.plot(history["critic_loss"], label="Critic Loss", color="red")
    ax3b = ax3.twinx()
    ax3b.plot(history["entropy"], label="Entropy", color="green", linestyle="--")
    ax3.set_ylabel("Loss")
    ax3b.set_ylabel("Entropy")
    ax3.set_title("PPO Losses")
    ax3.legend(loc="upper left")
    ax3b.legend(loc="upper right")
    ax3.set_xlabel("Primal Step")

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Training curves saved to {output_path}")
