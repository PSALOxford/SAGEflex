"""Evaluate an inference policy from one authoritative run directory."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
import json
from functools import partial
from os import PathLike
from pathlib import Path
from typing import Any

import jax

from sageflex.data.providers import BaseEpisodeProvider
from sageflex.data.scenario import EpisodeBatchWithMetadata
from sageflex.utils.config_loader import load_config

from .artifacts import (
    MetricRecord,
    RunBundle,
    evaluation_report_fingerprint,
    file_sha256,
    fingerprint_json,
    read_metrics,
    replace_evaluation_metrics,
    write_json_document,
    without_wall_times,
)
from .evaluator import EvaluationResult, aggregate_metrics, evaluate_policy
from .provenance import (
    capture_runtime_provenance,
    to_json_value,
    resolved_config_document,
)
from .runtime import build_experiment
from .saved_run import load_selected_policy, resolve_config_path, verify_run_compatibility
from .tracking import create_experiment_tracker


def run_evaluation(
    run_directory: str | PathLike[str],
    *,
    evaluation_seeds: Sequence[int] | None = None,
    mode: str = "independent",
    deterministic: bool = True,
    max_episodes: int | None = None,
    data_path: str | PathLike[str] | None = None,
) -> EvaluationResult:
    """Load, verify, and evaluate only the policy stored in ``run_directory``."""
    bundle = RunBundle.open(run_directory)
    failure_stage = "configuration"
    try:
        config_path = resolve_config_path(bundle.path)
        config = load_config(str(config_path))
        dataset_document = json.loads(
            (bundle.path / "dataset.json").read_text(encoding="utf-8")
        )["dataset"]
        resolved_data_path = data_path or dataset_document["local_path"]
        seeds = (
            (config.evaluation_seed,)
            if evaluation_seeds is None
            else tuple(evaluation_seeds)
        )
        if max_episodes is not None and (
            type(max_episodes) is not int or max_episodes <= 0
        ):
            raise ValueError("max_episodes must be None or a positive integer.")

        failure_stage = "runtime_build"
        with build_experiment(
            config,
            purpose="evaluation",
            config_path=config_path,
            data_path=resolved_data_path,
            saved_split_episode_ids=dataset_document["split_episode_ids"],
        ) as runtime:
            failure_stage = "compatibility"
            verify_run_compatibility(bundle, runtime)

            failure_stage = "policy_load"
            policy, policy_path, selected_policy_sha256 = load_selected_policy(
                bundle, runtime,
            )

            failure_stage = "rollout"
            evaluation = evaluate_policy(
                runtime.environment,
                policy,
                partial(
                    _test_episode_batches,
                    runtime.episode_provider,
                    mode=mode,
                    batch_size=config.evaluation_batch_size,
                    max_episodes=max_episodes,
                ),
                evaluation_seeds=seeds,
                mode=mode,
                deterministic=deterministic,
                constraint_mode=config.constraint_mode,
                constraint_penalties=config.constraint_penalties,
                batch_size=config.evaluation_batch_size,
            )
            evaluation_runtime = capture_runtime_provenance()
    except BaseException as error:
        _record_evaluation_failure(bundle, failure_stage, error)
        raise

    try:
        failure_stage = "protocol_identity"
        if file_sha256(policy_path) != selected_policy_sha256:
            raise ValueError(
                "Selected policy changed while evaluation was running."
            )
        completed_updates = _completed_updates(bundle.path)
        metrics_path = bundle.path / "metrics.jsonl"
        protocol = _evaluation_protocol(
            evaluation,
            max_episodes=max_episodes,
            selected_policy=(
                policy_path.relative_to(bundle.path.resolve()).as_posix()
            ),
            selected_policy_sha256=selected_policy_sha256,
        )
        report = to_json_value(evaluation, path="evaluation")
        report["schema_version"] = "1.1.0"
        report["protocol"] = protocol
        report["protocol_id"] = fingerprint_json(protocol)
        report["runtime"] = evaluation_runtime
        report["run_identity"] = bundle.identity.to_document()
        evaluation_id = evaluation_report_fingerprint(report)
        report["evaluation_id"] = evaluation_id
        report_relative_path = f"evaluations/{evaluation_id}.json"
        immutable_report = bundle.path / report_relative_path
        if immutable_report.is_file():
            existing_report = json.loads(
                immutable_report.read_text(encoding="utf-8")
            )
            if without_wall_times(existing_report) != without_wall_times(report):
                raise ValueError(
                    "Existing immutable evaluation report differs from its "
                    "content identity."
                )
            report = existing_report
    except BaseException as error:
        _record_evaluation_failure(bundle, failure_stage, error)
        raise
    try:
        tracking_state = json.loads(
            (bundle.path / "tracking.json").read_text(encoding="utf-8")
        )
        tracker = create_experiment_tracker(
            bundle.path,
            mode=tracking_state["mode"],
            local_run_id=None,
            local_sweep_id=tracking_state["local_sweep_id"],
            entity=tracking_state["entity"],
            project=tracking_state["project"],
            resolved_config=resolved_config_document(config),
        )
    except BaseException as error:
        _record_evaluation_failure(bundle, "tracking_setup", error)
        raise

    failure_stage = "metric_publication"
    try:
        metric_records = []
        seed_metric_values = []
        for seed_result in evaluation.per_seed:
            seed_metrics = aggregate_metrics(seed_result.aggregate)
            seed_metric_values.append((seed_result.seed, seed_metrics))
            metric_records.append(
                MetricRecord(
                    kind="evaluation",
                    split="test",
                    step=completed_updates,
                    sample_count=seed_result.aggregate.step_count,
                    seed=seed_result.seed,
                    episode_ids=tuple(
                        episode.source_block_id for episode in seed_result.episodes
                    ),
                    metrics=seed_metrics,
                    wall_time_seconds=seed_result.wall_time_seconds,
                    evaluation_id=evaluation_id,
                )
            )
        replace_evaluation_metrics(metrics_path, tuple(metric_records))

        failure_stage = "metrics_to_track"
        for seed, seed_metrics in seed_metric_values:
            tracker.log_evaluation(
                completed_updates,
                "test",
                seed_metrics,
                seed=seed,
                evaluation_id=evaluation_id,
            )
        tracker.log_evaluation(
            completed_updates,
            "test",
            aggregate_metrics(evaluation.aggregate),
            seed=None,
            evaluation_id=evaluation_id,
            scope="aggregate",
        )

        failure_stage = "report_publication"
        if not immutable_report.is_file():
            write_json_document(immutable_report, report)
        # This explicit latest copy preserves the convenient stable path while
        # every execution-specific report remains immutable and addressable.
        write_json_document(bundle.path / "evaluation.json", report)

        failure_stage = "tracking_report"
        tracker.log_artifact_metadata(
            f"evaluation_report_{evaluation_id}",
            {
                "path": report_relative_path,
                "evaluation_id": evaluation_id,
                "mode": evaluation.mode,
                "seed_count": len(evaluation.per_seed),
            },
        )
        failure_stage = "evaluation_metadata"
        bundle.update_details(
            {
                "last_evaluation": {
                    "status": "completed",
                    "evaluation_id": evaluation_id,
                    "report": report_relative_path,
                    "mode": evaluation.mode,
                    "deterministic": evaluation.deterministic,
                    "evaluation_seeds": list(evaluation.evaluation_seeds),
                    "episode_count": evaluation.aggregate.episode_count,
                }
            }
        )
    except BaseException as error:
        _record_evaluation_failure(
            bundle,
            failure_stage,
            error,
            evaluation_id=evaluation_id,
        )
        raise
    finally:
        tracker.finish()
    print(
        f"Evaluation | mode={evaluation.mode} | seeds={len(evaluation.per_seed)} | "
        f"episodes={evaluation.aggregate.episode_count} | "
        f"economic_cost_mean={evaluation.aggregate.economic_cost_mean:.4f}"
    )
    print(f"Report: {bundle.path / report_relative_path}")
    return evaluation


def _record_evaluation_failure(
    bundle: RunBundle,
    failure_stage: str,
    error: BaseException,
    *,
    evaluation_id: str | None = None,
) -> None:
    """Record one consistent failure summary without hiding the exception."""
    failure = {
        "status": "failed",
        "failure_stage": failure_stage,
        "error_type": type(error).__name__,
    }
    if evaluation_id is not None:
        failure["evaluation_id"] = evaluation_id
    bundle.update_details({"last_evaluation": failure})


def _evaluation_protocol(
    evaluation: EvaluationResult,
    *,
    max_episodes: int | None,
    selected_policy: str,
    selected_policy_sha256: str,
) -> dict[str, Any]:
    """Describe the policy, evaluator settings, and exact episode population."""
    return {
        "schema_version": "1.0.0",
        "mode": evaluation.mode,
        "constraint_mode": evaluation.constraint_mode,
        "deterministic": evaluation.deterministic,
        "information_set": evaluation.information_set,
        "requested_max_episodes": max_episodes,
        "evaluation_seeds": list(evaluation.evaluation_seeds),
        "selected_policy": selected_policy,
        "selected_policy_sha256": selected_policy_sha256,
        "episodes_by_seed": [
            {
                "seed": seed_result.seed,
                "episodes": [
                    {
                        "episode_index": episode.episode_index,
                        "source_block_id": episode.source_block_id,
                        "timeline_start": episode.timeline_start,
                        "timeline_end": episode.timeline_end,
                        "manifest_step": episode.manifest_step,
                    }
                    for episode in seed_result.episodes
                ],
            }
            for seed_result in evaluation.per_seed
        ],
    }


def _completed_updates(run_directory: Path) -> int:
    # Final metadata can be absent or stale after a failed training segment.
    # Use persisted training progress, not the selected policy's update number.
    return max(
        record.step
        for record in read_metrics(run_directory / "metrics.jsonl")
        if record.kind == "train"
    )


def _test_episode_batches(
    provider: BaseEpisodeProvider,
    *,
    mode: str,
    batch_size: int,
    max_episodes: int | None,
) -> Iterator[EpisodeBatchWithMetadata]:
    """Yield chronological test episodes; carry mode keeps one contiguous block."""
    if mode == "chronological_carry":
        episode_count = (
            provider.get_split_episode_count("test")
        )
        if max_episodes is not None:
            episode_count = min(episode_count, max_episodes)
        yield provider.contiguous(
            split="test",
            start=0,
            count=episode_count,
        )
        return

    # The iterator seed is inert when shuffle=False.
    iterator = provider.batches(
        split="test",
        batch_size=batch_size,
        seed=0,
        shuffle=False,
        repeat=False,
    )
    try:
        episode_count = 0
        for batch in iterator:
            if max_episodes is not None and episode_count >= max_episodes:
                break
            if max_episodes is not None:
                remaining = max_episodes - episode_count
                batch = EpisodeBatchWithMetadata(
                    profiles=jax.tree.map(lambda rows: rows[:remaining], batch.profiles),
                    metadata=batch.metadata[:remaining],
                )
            episode_count += len(batch.metadata)
            yield batch
    finally:
        iterator.close()
