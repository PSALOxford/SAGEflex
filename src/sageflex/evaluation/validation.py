"""Validate training policies and select a checkpoint from held-out episodes."""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any

import numpy as np

from sageflex.algorithms.api import Learner
from sageflex.algorithms.config import SelectionCriterion

from sageflex.algorithm_tools.artifacts import (
    MetricRecord,
    RunBundle,
    environment_metadata_document,
    file_sha256,
    replace_evaluation_metrics,
    save_policy_artifact,
    write_json_document,
)
from sageflex.evaluation.policy import (
    EvaluationResult,
    aggregate_metrics,
    evaluate_policy,
)
from sageflex.api import ExperimentRuntime
from sageflex.algorithm_tools.tracking import ExperimentTracker


@dataclass(frozen=True, slots=True)
class ValidationSelection:
    """Validation scores and ranking criterion at one training update."""

    selection_criterion: SelectionCriterion
    step: int
    episode_count: int
    step_count: int
    episode_return_mean: float | None
    economic_cost_mean: float
    normalized_constraint_violation_mean: float
    normalized_constraint_violation_worst_seed: float
    feasibility_tolerance: float | None
    feasible: bool | None

    @property
    def normalized_constraint_violation(self) -> float:
        """Violation statistic recorded for the selection criterion."""
        if self.selection_criterion == "constraint":
            return self.normalized_constraint_violation_worst_seed
        return self.normalized_constraint_violation_mean

    @property
    def score(self) -> float:
        if self.selection_criterion == "reward":
            assert self.episode_return_mean is not None
            return self.episode_return_mean
        return self.economic_cost_mean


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
            batch_size=runtime.config.evaluation_batch_size,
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
        primal_dual=runtime.config.primal_dual,
        constraint_penalties=runtime.config.constraint_penalties,
        batch_size=runtime.config.evaluation_batch_size,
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
    """Record validation metrics and optionally select the best checkpoint."""
    config = runtime.config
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
        config.selection_criterion,
        config.feasibility_tolerance,
    )
    rank_policies = config.selection_strategy == "validation"
    improved = rank_policies and (
        previous_best is None or _selection_key(candidate) < _selection_key(previous_best)
    )
    if improved:
        validation_policy = learner.export_policy(
            learner_state,
            runtime.environment_metadata,
        )
        policy_digest = save_policy_artifact(
            bundle.path / "policies" / f"validation_{step:08d}.msgpack",
            validation_policy,
            environment_metadata=environment_metadata_document(
                runtime.environment_metadata
            ),
        )
        # Resume can select this policy as soon as its metrics are visible.
        write_validation_selection(
            bundle,
            candidate,
            tuple(seed_result.seed for seed_result, _ in seed_rows),
            policy_digest=policy_digest,
        )

    replace_evaluation_metrics(bundle.path / "metrics.jsonl", records)
    summary = {
        "economic_cost_mean": candidate.economic_cost_mean,
        "normalized_constraint_violation_mean": candidate.normalized_constraint_violation_mean,
    }
    if candidate.episode_return_mean is not None:
        summary["episode_return_mean"] = candidate.episode_return_mean
    if candidate.selection_criterion == "constraint":
        summary["normalized_constraint_violation_worst_seed"] = (
            candidate.normalized_constraint_violation_worst_seed
        )
        if candidate.feasible is not None:
            summary["feasible"] = float(candidate.feasible)
    tracker.log_evaluation(
        step,
        "validation",
        summary,
        seed=None,
        scope="aggregate",
    )

    rendered = f"Validation | step={step} | seeds={len(seed_rows)}"
    if candidate.selection_criterion == "reward":
        rendered += f" | episode_return_mean={candidate.score:.4f}"
    else:
        rendered += (
            f" | economic_cost_mean={candidate.score:.4f} | "
            "normalized_constraint_violation_worst_seed="
            f"{candidate.normalized_constraint_violation_worst_seed:.6f}"
        )
        if candidate.feasible is not None:
            rendered += f" | feasible={candidate.feasible}"
    if rank_policies:
        rendered += " | best=updated" if improved else " | best=kept"
    print(rendered)

    if not rank_policies or improved:
        return candidate
    assert previous_best is not None
    return previous_best


def select_best_validation(
    records: tuple[MetricRecord, ...],
    selection_criterion: SelectionCriterion,
    feasibility_tolerance: float | None,
    validation_seeds: tuple[int, ...],
) -> ValidationSelection | None:
    grouped: dict[int, list[MetricRecord]] = {}
    for record in records:
        if record.kind != "evaluation" or record.split != "validation":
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
            selection_criterion,
            validation_seeds,
        )
        if not complete_records:
            continue
        candidates.append(
            selection_from_records(
                complete_records,
                selection_criterion,
                feasibility_tolerance,
            )
        )
    if not candidates:
        return None
    return min(candidates, key=_selection_key)


def validation_records_for_step(
    records: tuple[MetricRecord, ...],
    step: int,
    selection_criterion: SelectionCriterion,
    validation_seeds: tuple[int, ...],
) -> tuple[MetricRecord, ...]:
    required_metrics = {
        "economic_cost_mean",
        "normalized_constraint_violation_mean",
    }
    if selection_criterion == "reward":
        required_metrics.add("episode_return_mean")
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


def selection_from_records(
    records: tuple[MetricRecord, ...],
    selection_criterion: SelectionCriterion,
    feasibility_tolerance: float | None,
) -> ValidationSelection:
    step = records[0].step
    cost = float(np.mean([record.metrics["economic_cost_mean"] for record in records]))
    violations = [
        record.metrics["normalized_constraint_violation_mean"] for record in records
    ]
    # Fixed-penalty policies have a return even when ranked by constraints.
    returns = [
        record.metrics["episode_return_mean"]
        for record in records
        if "episode_return_mean" in record.metrics
    ]
    if selection_criterion == "reward":
        feasibility_tolerance = None
    worst_violation = float(max(violations))
    return ValidationSelection(
        selection_criterion=selection_criterion,
        step=step,
        episode_count=sum(len(record.episode_ids) for record in records),
        step_count=sum(record.sample_count for record in records),
        episode_return_mean=float(np.mean(returns)) if len(returns) == len(records) else None,
        economic_cost_mean=cost,
        normalized_constraint_violation_mean=float(np.mean(violations)),
        normalized_constraint_violation_worst_seed=worst_violation,
        feasibility_tolerance=feasibility_tolerance,
        feasible=(
            None if feasibility_tolerance is None else worst_violation <= feasibility_tolerance
        ),
    )


def validation_rank(
    criterion: SelectionCriterion,
    score: float,
    violation: float,
    feasible: bool | None,
) -> tuple[float, ...]:
    """Lower ranks win. The caller breaks ties by step or sweep candidate ID."""
    if criterion == "reward":
        return (-score,)
    if feasible is None:
        raise ValueError("Constraint selection requires feasibility_tolerance.")
    if feasible:
        return (0, score, violation)
    return (1, violation, score)


def _selection_key(selection: ValidationSelection) -> tuple[float, ...]:
    rank = validation_rank(
        selection.selection_criterion,
        selection.score,
        selection.normalized_constraint_violation,
        selection.feasible,
    )
    return (*rank, selection.step)


def write_validation_selection(
    bundle: RunBundle,
    selection: ValidationSelection,
    validation_seeds: tuple[int, ...],
    *,
    policy_digest: str | None = None,
) -> None:
    policy = f"policies/validation_{selection.step:08d}.msgpack"
    document = validation_selection_document(selection, validation_seeds, policy=policy)
    path = bundle.path / "selection.json"
    # A resume from an earlier checkpoint may select an earlier best policy.
    hashes = {}
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous["run_identity"] != bundle.identity.fingerprint:
            raise ValueError("Validation selection belongs to a different run.")
        hashes = previous["policy_hashes"]
    if policy_digest is None:
        policy_digest = hashes[policy]
        if file_sha256(bundle.path / policy) != policy_digest:
            raise ValueError("Selected validation policy changed since training.")
    hashes[policy] = policy_digest
    document["policy_hashes"] = hashes
    document["policy_sha256"] = policy_digest
    document["run_identity"] = bundle.identity.fingerprint
    write_json_document(path, document)


def validation_selection_document(
    selection: ValidationSelection,
    validation_seeds: tuple[int, ...],
    *,
    policy: str | None,
) -> dict[str, Any]:
    document: dict[str, Any] = {
        "schema_version": "1.1.0",
        "strategy": "validation",
        "selection_criterion": selection.selection_criterion,
        "split": "validation",
        "validation_seeds": list(validation_seeds),
        "economic_cost_mean": selection.economic_cost_mean,
        "normalized_constraint_violation": (selection.normalized_constraint_violation),
        "step": selection.step,
        "score": selection.score,
    }
    if policy is not None:
        document["policy"] = policy
    if selection.selection_criterion == "reward":
        document.update(
            {
                "rule": "maximize_episode_return",
                "metric": "episode_return_mean",
                "direction": "maximize",
                "seed_aggregation": "mean",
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
            }
        )
    return document
