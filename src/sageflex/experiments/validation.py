"""Validate training policies and select a checkpoint from held-out episodes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from sageflex.algorithms.api import Learner

from .artifacts import (
    MetricRecord,
    RunBundle,
    environment_metadata_document,
    replace_evaluation_metrics,
    save_policy_artifact,
    write_json_document,
)
from .evaluator import EvaluationResult, aggregate_metrics, evaluate_policy
from .runtime import ExperimentRuntime
from .tracking import ExperimentTracker, _recorded_evaluation_events


@dataclass(frozen=True, slots=True)
class ValidationSelection:
    """Validation scores and constraint mode at one training update."""

    constraint_mode: str
    step: int
    episode_return_mean: float | None
    economic_cost_mean: float
    normalized_constraint_violation: float
    feasibility_tolerance: float | None
    feasible: bool | None


def evaluate_validation(
    runtime: ExperimentRuntime,
    policy: Any,
    evaluation_seeds: tuple[int, ...],
) -> EvaluationResult:
    """Evaluate one policy without disturbing the training iterator."""

    def episode_batches():
        # The iterator seed is inert when shuffle=False; held-out order is temporal.
        iterator = runtime.episode_provider.batches(
            split="validation",
            batch_size=runtime.resolved.config.evaluation_batch_size,
            seed=0,
            shuffle=False,
            repeat=False,
        )
        try:
            yield from iterator
        finally:
            iterator.close()

    return evaluate_policy(
        runtime.environment,
        policy,
        episode_batches,
        evaluation_seeds=evaluation_seeds,
        mode="independent",
        deterministic=True,
        constraint_mode=runtime.resolved.config.constraint_mode,
        constraint_penalties=runtime.resolved.config.constraint_penalties,
        batch_size=runtime.resolved.config.evaluation_batch_size,
    )


def publish_validation(
    runtime: ExperimentRuntime,
    learner: Learner,
    learner_state: Any,
    bundle: RunBundle,
    tracker: ExperimentTracker,
    evaluation_result: EvaluationResult,
    step: int,
    previous_best: ValidationSelection | None,
) -> ValidationSelection:
    """Publish validation evidence and apply the configured constraint mode."""
    config = runtime.resolved.config
    seed_rows = tuple(
        (seed_result, aggregate_metrics(seed_result.aggregate))
        for seed_result in evaluation_result.per_seed
    )
    records = tuple(
        MetricRecord(
            kind="evaluation",
            split="validation",
            step=step,
            sample_count=seed_result.aggregate.step_count,
            seed=seed_result.seed,
            episode_ids=tuple(
                episode.source_block_id for episode in seed_result.episodes
            ),
            metrics=metrics,
            wall_time_seconds=seed_result.wall_time_seconds,
        )
        for seed_result, metrics in seed_rows
    )
    candidate = selection_from_records(
        records,
        config.constraint_mode,
        config.feasibility_tolerance,
    )
    improved = previous_best is None or _selection_key(
        candidate
    ) < _selection_key(previous_best)
    if improved:
        validation_policy = learner.export_policy(
            learner_state, runtime.environment_metadata,
        )
        save_policy_artifact(
            bundle.path / "policies" / f"validation_{step:08d}.msgpack",
            validation_policy,
            environment_metadata=environment_metadata_document(runtime.environment_metadata),
        )

    replace_evaluation_metrics(bundle.path / "metrics.jsonl", records)
    log_validation_tracking(
        tracker,
        bundle.path,
        records,
        candidate,
    )

    status = "updated" if improved else "kept"
    if candidate.constraint_mode == "soft":
        rendered = (
            f"Validation | step={step} | seeds={len(seed_rows)} | "
            f"episode_return_mean={candidate.episode_return_mean:.4f} | "
            f"best={status}"
        )
    else:
        rendered = (
            f"Validation | step={step} | seeds={len(seed_rows)} | "
            f"cost={candidate.economic_cost_mean:.4f} | "
            "violation_worst_seed="
            f"{candidate.normalized_constraint_violation:.6f} | "
            f"feasible={candidate.feasible} | best={status}"
        )
    print(rendered)

    if not improved:
        assert previous_best is not None
        return previous_best
    write_validation_selection(
        bundle,
        candidate,
        tuple(seed_result.seed for seed_result, _ in seed_rows),
    )
    return candidate


def select_best_validation(
    records: tuple[MetricRecord, ...],
    constraint_mode: str,
    feasibility_tolerance: float | None,
    validation_seeds: tuple[int, ...],
) -> ValidationSelection | None:
    grouped: dict[int, list[MetricRecord]] = {}
    for record in records:
        if (
            record.kind != "evaluation"
            or record.split != "validation"
        ):
            continue
        rows = grouped.setdefault(record.step, [])
        if any(row.seed == record.seed for row in rows):
            raise ValueError(
                f"Duplicate validation metric for step={record.step}, "
                f"seed={record.seed}."
            )
        rows.append(record)
    candidates: list[ValidationSelection] = []
    for step, rows in grouped.items():
        complete_records = validation_records_for_step(
            tuple(rows),
            step,
            constraint_mode,
            validation_seeds,
        )
        if not complete_records:
            continue
        candidates.append(
            selection_from_records(
                complete_records,
                constraint_mode,
                feasibility_tolerance,
            )
        )
    if not candidates:
        return None
    return min(candidates, key=_selection_key)


def validation_records_for_step(
    records: tuple[MetricRecord, ...],
    step: int,
    constraint_mode: str,
    validation_seeds: tuple[int, ...],
) -> tuple[MetricRecord, ...]:
    required_metrics = {
        "economic_cost_mean",
        "normalized_constraint_violation_mean",
    }
    if constraint_mode == "soft":
        required_metrics.add("episode_return_mean")
    elif constraint_mode != "hard":
        raise ValueError("constraint_mode must be exactly 'soft' or 'hard'.")
    by_seed: dict[int, MetricRecord] = {}
    for record in records:
        if (
            record.kind != "evaluation"
            or record.split != "validation"
            or record.step != step
            or not required_metrics.issubset(record.metrics)
        ):
            continue
        if record.seed in by_seed:
            return ()
        by_seed[record.seed] = record
    if set(by_seed) != set(validation_seeds):
        return ()
    return tuple(by_seed[seed] for seed in validation_seeds)


def log_validation_tracking(
    tracker: ExperimentTracker,
    run_directory: Path,
    records: tuple[MetricRecord, ...],
    selection: ValidationSelection,
) -> None:
    """Mirror the validation summary once per persisted tracking event."""
    if not records:
        raise ValueError("Validation metric records cannot be empty.")
    step = records[0].step
    if any(record.step != step for record in records):
        raise ValueError("Validation tracking records must share one step.")
    existing = _recorded_evaluation_events(
        run_directory,
        step=step,
        split="validation",
    )

    if selection.constraint_mode == "soft":
        if selection.episode_return_mean is None:
            raise ValueError("Soft validation tracking requires episode return.")
        summary = {
            "episode_return_mean": selection.episode_return_mean,
            "economic_cost_mean": selection.economic_cost_mean,
            "normalized_constraint_violation_mean": (
                selection.normalized_constraint_violation
            ),
        }
    else:
        summary = {
            "economic_cost_mean": selection.economic_cost_mean,
            "normalized_constraint_violation_worst_seed": (
                selection.normalized_constraint_violation
            ),
            "feasible": 1.0 if selection.feasible else 0.0,
        }
    already_recorded = any(
        event["scope"] == "aggregate"
        and event["seed"] is None
        and event["scalars"] == summary
        for event in existing
    )
    if not already_recorded:
        tracker.log_evaluation(
            step,
            "validation",
            summary,
            seed=None,
            scope="aggregate",
        )


def selection_from_records(
    records: tuple[MetricRecord, ...],
    constraint_mode: str,
    feasibility_tolerance: float | None,
) -> ValidationSelection:
    if not records:
        raise ValueError("Validation selection requires at least one seed record.")
    step = records[0].step
    if any(record.step != step for record in records):
        raise ValueError("Validation selection records must share one step.")
    required = {
        "economic_cost_mean",
        "normalized_constraint_violation_mean",
    }
    if constraint_mode == "soft":
        required.add("episode_return_mean")
    elif constraint_mode != "hard":
        raise ValueError("constraint_mode must be exactly 'soft' or 'hard'.")
    if any(not required.issubset(record.metrics) for record in records):
        raise ValueError(
            f"Validation records for {constraint_mode!r} selection are incomplete."
        )
    cost = float(
        np.mean([record.metrics["economic_cost_mean"] for record in records])
    )
    violations = [
        record.metrics["normalized_constraint_violation_mean"]
        for record in records
    ]
    if constraint_mode == "soft":
        return ValidationSelection(
            constraint_mode="soft",
            step=step,
            episode_return_mean=float(
                np.mean([record.metrics["episode_return_mean"] for record in records])
            ),
            economic_cost_mean=cost,
            normalized_constraint_violation=float(np.mean(violations)),
            feasibility_tolerance=None,
            feasible=None,
        )
    if feasibility_tolerance is None:
        raise ValueError("Hard selection requires feasibility_tolerance.")
    worst_violation = float(max(violations))
    return ValidationSelection(
        constraint_mode="hard",
        step=step,
        episode_return_mean=None,
        economic_cost_mean=cost,
        normalized_constraint_violation=worst_violation,
        feasibility_tolerance=feasibility_tolerance,
        feasible=worst_violation <= feasibility_tolerance,
    )


def _selection_key(selection: ValidationSelection) -> tuple[float, ...]:
    if selection.constraint_mode == "soft":
        if selection.episode_return_mean is None:
            raise ValueError("Soft selection requires episode return.")
        return (-selection.episode_return_mean, float(selection.step))
    if selection.constraint_mode == "hard":
        feasible_rank = 0.0 if selection.feasible else 1.0
        if selection.feasible:
            return (
                feasible_rank,
                selection.economic_cost_mean,
                selection.normalized_constraint_violation,
                float(selection.step),
            )
        return (
            feasible_rank,
            selection.normalized_constraint_violation,
            selection.economic_cost_mean,
            float(selection.step),
        )
    raise ValueError("constraint_mode must be exactly 'soft' or 'hard'.")


def write_validation_selection(
    bundle: RunBundle,
    selection: ValidationSelection,
    validation_seeds: tuple[int, ...],
) -> None:
    policy = f"policies/validation_{selection.step:08d}.msgpack"
    if not (bundle.path / policy).is_file():
        raise FileNotFoundError(
            f"Validation-selected policy is unavailable: {bundle.path / policy}"
        )
    write_json_document(
        bundle.path / "selection.json",
        validation_selection_document(selection, validation_seeds, policy=policy),
    )


def validation_selection_document(
    selection: ValidationSelection,
    validation_seeds: tuple[int, ...],
    *,
    policy: str | None,
) -> dict[str, Any]:
    document: dict[str, Any] = {
        "schema_version": "1.0.0",
        "strategy": "validation",
        "constraint_mode": selection.constraint_mode,
        "split": "validation",
        "validation_seeds": list(validation_seeds),
        "economic_cost_mean": selection.economic_cost_mean,
        "normalized_constraint_violation": (
            selection.normalized_constraint_violation
        ),
        "step": selection.step,
    }
    if policy is not None:
        document["policy"] = policy
    if selection.constraint_mode == "soft":
        document.update(
            {
                "rule": "maximize_episode_return",
                "metric": "episode_return_mean",
                "direction": "maximize",
                "seed_aggregation": "mean",
                "score": selection.episode_return_mean,
            }
        )
    else:
        document.update(
            {
                "rule": "feasibility_first",
                "cost_metric": "economic_cost_mean",
                "violation_metric": "normalized_constraint_violation_mean",
                "feasibility_tolerance": selection.feasibility_tolerance,
                "seed_aggregation": {"cost": "mean", "violation": "max"},
                "feasible": selection.feasible,
                "score": selection.economic_cost_mean,
            }
        )
    return document
