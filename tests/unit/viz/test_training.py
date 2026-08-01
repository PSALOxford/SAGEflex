"""Tests for validation-selected run cost plots."""

import json
from pathlib import Path

import numpy as np

from sageflex.experiments.artifacts import MetricRecord, append_metric
from sageflex.viz import plot_run_costs
from sageflex.viz.training import _evaluation_cost_series


def _record(
    kind: str,
    split: str,
    step: int,
    cost: float,
    *,
    evaluation_id: str | None = None,
) -> MetricRecord:
    metric_name = "cost" if kind == "train" else "economic_cost_mean"
    metrics = {metric_name: cost}
    if kind == "evaluation":
        metrics.update(
            {
                "agent/soc_step/frequency": 0.25,
                "global/substation/frequency": 0.0,
            }
        )
    return MetricRecord(
        kind=kind,
        split=split,
        step=step,
        sample_count=1,
        seed=7,
        episode_ids=(0,),
        metrics=metrics,
        wall_time_seconds=0.1,
        evaluation_id=evaluation_id,
    )


def test_evaluation_cost_series_uses_the_selected_policy_step_for_test() -> None:
    records = (
        _record("evaluation", "validation", 50, 5.5),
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
    assert series.selected_step == 50
    assert series.selected_cost == 5.5


def test_plot_run_costs_reads_validation_selected_run(tmp_path: Path) -> None:
    metrics_path = tmp_path / "metrics.jsonl"
    append_metric(metrics_path, _record("train", "train", 0, 8.0))
    append_metric(metrics_path, _record("train", "train", 10, 6.0))
    append_metric(metrics_path, _record("evaluation", "validation", 10, 5.5))
    append_metric(
        metrics_path,
        _record(
            "evaluation",
            "test",
            20,
            5.7,
            evaluation_id="a" * 64,
        ),
    )
    (tmp_path / "selection.json").write_text(
        json.dumps(
            {
                "split": "validation",
                "metric": "economic_cost_mean",
                "step": 10,
                "score": 5.5,
                "policy": "policies/validation_00000010.msgpack",
            }
        ),
        encoding="utf-8",
    )
    evaluation_id = "a" * 64
    (tmp_path / "evaluations").mkdir()
    (tmp_path / "evaluations" / f"{evaluation_id}.json").write_text(
        json.dumps(
            {
                "evaluation_id": evaluation_id,
                "protocol": {
                    "selected_policy": "policies/validation_00000010.msgpack"
                },
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "resolved_config.json").write_text(
        json.dumps(
            {
                "config": {
                    "constraint_coeffs": {
                        "soc_step": 1.0,
                        "substation": 1.0,
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    output_path = plot_run_costs(tmp_path)

    assert output_path == tmp_path / "learning.png"
    assert output_path.is_file()


def test_plot_run_costs_rejects_test_metrics_from_an_old_policy(
    tmp_path: Path,
) -> None:
    metrics_path = tmp_path / "metrics.jsonl"
    append_metric(metrics_path, _record("train", "train", 10, 6.0))
    append_metric(metrics_path, _record("evaluation", "validation", 10, 5.5))
    evaluation_id = "a" * 64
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
    (tmp_path / "selection.json").write_text(
        json.dumps(
            {
                "split": "validation",
                "metric": "economic_cost_mean",
                "step": 10,
                "score": 5.5,
                "policy": "policies/validation_00000010.msgpack",
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "resolved_config.json").write_text(
        json.dumps({"config": {"constraint_coeffs": {"soc_step": 1.0}}}),
        encoding="utf-8",
    )
    (tmp_path / "evaluations").mkdir()
    (tmp_path / "evaluations" / f"{evaluation_id}.json").write_text(
        json.dumps(
            {
                "evaluation_id": evaluation_id,
                "protocol": {"selected_policy": "policies/final.msgpack"},
            }
        ),
        encoding="utf-8",
    )

    with np.testing.assert_raises_regex(
        ValueError, "different selected policy"
    ):
        plot_run_costs(tmp_path)
