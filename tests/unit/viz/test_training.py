"""Tests for validation-selected run cost plots."""

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pytest

from sageflex.algorithm_tools.artifacts import MetricRecord, append_metric, fingerprint_json
from sageflex.viz_tools import plot_run_costs, plot_training_curves
from sageflex.viz_tools.training import _evaluation_cost_series


@pytest.mark.parametrize("update_steps", (None, (0, 50, 125)))
@pytest.mark.parametrize("primal_dual", (False, True))
def test_training_curves_preserve_update_coordinates(tmp_path, update_steps, primal_dual):
    history = {
        name: np.asarray([1.0, 0.7, 0.4], dtype=np.float32)
        for name in ("cost", "actor_loss", "critic_loss", "entropy", "ratio", "vio_soc_end")
    }
    if primal_dual:
        history["lam_soc_end"] = np.asarray([0.0, 1.0, 2.0], dtype=np.float32)
    output_path = tmp_path / "training.png"
    with patch("sageflex.viz_tools.training.plt.close", wraps=plt.close) as close_figure:
        plot_training_curves(history, output_path, update_steps=update_steps)
    figure = close_figure.call_args.args[0]
    expected_steps = np.arange(3) if update_steps is None else update_steps
    for axis in figure.axes:
        for line in axis.lines:
            np.testing.assert_array_equal(line.get_xdata(), expected_steps)
    assert figure.axes[2].get_xlabel() == (
        "Metric record index" if update_steps is None else "Completed updates"
    )
    assert output_path.is_file()


def _record(
    kind: str,
    split: str,
    step: int,
    cost: float,
    *,
    seed: int = 7,
    episode_return: float | None = -0.25,
    normalized_violation: float = 0.1,
    evaluation_id: str | None = None,
) -> MetricRecord:
    metric_name = "cost" if kind == "train" else "economic_cost_mean"
    metrics = {metric_name: cost}
    if kind == "evaluation":
        metrics.update(
            {
                "normalized_constraint_violation_mean": normalized_violation,
                "agent/soc_step/frequency": 0.25,
                "global/substation/frequency": 0.0,
            }
        )
        if episode_return is not None:
            metrics["episode_return_mean"] = episode_return
    return MetricRecord(
        kind=kind,
        split=split,
        step=step,
        sample_count=1,
        seed=seed,
        episode_ids=(0,),
        metrics=metrics,
        wall_time_seconds=0.1,
        evaluation_id=evaluation_id,
    )


def test_evaluation_cost_series_uses_the_selected_policy_step_for_test() -> None:
    records = (
        _record(
            "evaluation",
            "validation",
            50,
            5.0,
            seed=7,
            episode_return=-0.2,
        ),
        _record(
            "evaluation",
            "validation",
            50,
            6.0,
            seed=8,
            episode_return=-0.3,
        ),
        _record("evaluation", "validation", 200, 5.8),
        _record(
            "evaluation",
            "test",
            200,
            5.7,
            evaluation_id="a" * 64,
        ),
    )

    series = _evaluation_cost_series(records, selected_step=50)

    np.testing.assert_array_equal(series.validation_steps, [50, 200])
    np.testing.assert_array_equal(series.test_steps, [50])
    np.testing.assert_allclose(series.validation_returns, [-0.25, -0.25])
    assert series.selected_step == 50
    assert series.selected_cost == 5.5


def test_plot_run_costs_reads_validation_selected_run(tmp_path: Path) -> None:
    metrics_path = tmp_path / "metrics.jsonl"
    append_metric(metrics_path, _record("train", "train", 0, 8.0))
    append_metric(metrics_path, _record("train", "train", 10, 6.0))
    append_metric(
        metrics_path,
        _record(
            "evaluation",
            "validation",
            10,
            5.0,
            seed=7,
            episode_return=None,
            normalized_violation=0.1,
        ),
    )
    append_metric(
        metrics_path,
        _record(
            "evaluation",
            "validation",
            10,
            6.0,
            seed=8,
            episode_return=None,
            normalized_violation=0.2,
        ),
    )
    (tmp_path / "selection.json").write_text(
        json.dumps(
            {
                "split": "validation",
                "selection_criterion": "constraint",
                "step": 10,
                "score": 5.5,
                "economic_cost_mean": 5.5,
                "normalized_constraint_violation": 0.2,
                "feasibility_tolerance": 0.01,
                "policy_sha256": hashlib.sha256(b"selected policy").hexdigest(),
                "policy": "policies/validation_00000010.msgpack",
            }
        ),
        encoding="utf-8",
    )
    policy_path = tmp_path / "policies" / "validation_00000010.msgpack"
    policy_path.parent.mkdir()
    policy_path.write_bytes(b"selected policy")
    protocol = {
        "selected_policy": "policies/validation_00000010.msgpack",
        "selected_policy_sha256": hashlib.sha256(
            policy_path.read_bytes()
        ).hexdigest(),
    }
    evaluation_id = fingerprint_json(protocol)
    policy_path.unlink()  # The recorded metrics remain plottable without policy weights.
    append_metric(
        metrics_path,
        _record(
            "evaluation",
            "test",
            20,
            5.7,
            episode_return=None,
            normalized_violation=0.15,
            evaluation_id=evaluation_id,
        ),
    )
    (tmp_path / "evaluations").mkdir()
    (tmp_path / "evaluations" / f"{evaluation_id}.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "evaluation_id": evaluation_id,
                "protocol": protocol,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "evaluation.json").write_text(
        (tmp_path / "evaluations" / f"{evaluation_id}.json").read_text(),
        encoding="utf-8",
    )
    # Another execution must not give a repeated seed extra weight in the plot.
    earlier_test = _record("evaluation", "test", 20, 99.0, evaluation_id="b" * 64)
    earlier_test.metrics["agent/soc_step/frequency"] = 1.0
    append_metric(metrics_path, earlier_test)
    (tmp_path / "metadata.json").write_text(
        json.dumps(
            {
                "environment": {
                    "agent_constraint_names": ["soc_step"],
                    "global_constraint_names": ["substation"],
                }
            }
        ),
        encoding="utf-8",
    )

    with patch("sageflex.viz_tools.training.plt.close", wraps=plt.close) as close_figure:
        output_path = plot_run_costs(tmp_path)
    figure = close_figure.call_args.args[0]
    test_cost_points = figure.axes[2].collections[-1].get_offsets()
    np.testing.assert_allclose(test_cost_points[:, 1], [5.7])
    test_constraint_bars = figure.axes[3].containers[1]
    np.testing.assert_allclose([bar.get_height() for bar in test_constraint_bars], [0.25, 0.0])

    assert output_path == tmp_path / "learning.png"
    assert output_path.is_file()


@pytest.mark.parametrize(
    ("reported_policy", "reported_digest", "tamper_protocol"),
    (
        (
            "policies/final.msgpack",
            hashlib.sha256(b"selected policy").hexdigest(),
            False,
        ),
        ("policies/validation_00000010.msgpack", "0" * 64, False),
        (
            "policies/validation_00000010.msgpack",
            hashlib.sha256(b"selected policy").hexdigest(),
            True,
        ),
    ),
)
def test_plot_run_costs_rejects_unbound_test_evidence(
    tmp_path: Path,
    reported_policy: str,
    reported_digest: str,
    tamper_protocol: bool,
) -> None:
    metrics_path = tmp_path / "metrics.jsonl"
    append_metric(metrics_path, _record("train", "train", 10, 6.0))
    append_metric(metrics_path, _record("evaluation", "validation", 10, 5.5))
    (tmp_path / "selection.json").write_text(
        json.dumps(
            {
                "split": "validation",
                "constraint_mode": "soft",
                "metric": "episode_return_mean",
                "step": 10,
                "score": -0.25,
                "economic_cost_mean": 5.5,
                "policy": "policies/validation_00000010.msgpack",
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "metadata.json").write_text(
        json.dumps(
            {
                "environment": {
                    "agent_constraint_names": ["soc_step"],
                    "global_constraint_names": [],
                }
            }
        ),
        encoding="utf-8",
    )
    policy_path = tmp_path / "policies" / "validation_00000010.msgpack"
    policy_path.parent.mkdir()
    policy_path.write_bytes(b"selected policy")
    protocol = {
        "selected_policy": reported_policy,
        "selected_policy_sha256": reported_digest,
    }
    evaluation_id = fingerprint_json(protocol)
    if tamper_protocol:
        protocol["unbound_field"] = "tampered"
    append_metric(
        metrics_path,
        _record(
            "evaluation",
            "test",
            20,
            5.7,
            evaluation_id=evaluation_id,
        ),
    )
    (tmp_path / "evaluations").mkdir()
    (tmp_path / "evaluations" / f"{evaluation_id}.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "evaluation_id": evaluation_id,
                "protocol": protocol,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "evaluation.json").write_text(
        (tmp_path / "evaluations" / f"{evaluation_id}.json").read_text(),
        encoding="utf-8",
    )

    message = (
        "invalid evaluation identity" if tamper_protocol
        else "different selected policy artifact"
    )
    with pytest.raises(ValueError, match=message):
        plot_run_costs(tmp_path)
