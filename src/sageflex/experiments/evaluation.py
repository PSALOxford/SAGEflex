"""Evaluate an inference policy from one authoritative run directory."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
import hashlib
import json
from pathlib import Path
from typing import Any

from sageflex.data.scenario import ScenarioBatch
from sageflex.utils.config_loader import load_config

from .artifacts import (
    MetricRecord,
    RunBundle,
    build_run_identity,
    capture_source_provenance,
    environment_metadata_document,
    fingerprint_json,
    load_policy_artifact,
    replace_evaluation_metrics,
    write_json_document,
)
from .evaluator import EvaluationResult, aggregate_metrics, evaluate_policy
from .provenance import (
    dataset_provenance,
    environment_document,
    json_value,
    normalization_provenance,
    resolved_config_document,
    runtime_callables,
    shape_document,
)
from .runtime import ExperimentRuntime, build_experiment
from .tracking import create_tracking_sink


def run_evaluation(
    run_dir: str | Path,
    *,
    evaluation_seeds: Sequence[int] | None = None,
    mode: str = "independent",
    deterministic: bool = True,
    max_episodes: int | None = None,
    data_path: str | Path | None = None,
) -> EvaluationResult:
    """Load, verify, and evaluate only the policy stored in ``run_dir``."""
    bundle = RunBundle.open(run_dir)
    failure_stage = "configuration"
    try:
        config_path = _resolve_config_path(bundle.path)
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
            split_episode_ids=dataset_document["split_episode_ids"],
        ) as runtime:
            failure_stage = "compatibility"
            _verify_run_compatibility(bundle, runtime)

            failure_stage = "policy_load"
            entry = runtime.resolved.algorithm
            policy_path = _selected_policy_path(bundle.path)
            stored = load_policy_artifact(
                policy_path,
                expected_algorithm=entry.name,
                expected_environment_metadata=environment_metadata_document(
                    runtime.metadata
                ),
                decode_policy_config=entry.decode_policy_config,
            )
            selected_policy_sha256 = stored.artifact_sha256
            policy = entry.load_policy(stored.policy, runtime.metadata)

            def scenarios() -> Iterator[ScenarioBatch]:
                if mode == "chronological_carry":
                    episode_count = (
                        runtime.scenarios.get_split_episode_count("test")
                        if max_episodes is None
                        else max_episodes
                    )
                    yield runtime.scenarios.contiguous(
                        split="test",
                        start=0,
                        count=episode_count,
                    )
                    return

                iterator = runtime.scenarios.batches(
                    split="test",
                    batch_size=1,
                    seed=config.split_seed,
                    shuffle=False,
                    repeat=False,
                )
                try:
                    for index, batch in enumerate(iterator):
                        if max_episodes is not None and index >= max_episodes:
                            break
                        yield batch
                finally:
                    iterator.close()

            failure_stage = "rollout"
            result = evaluate_policy(
                runtime.env,
                policy,
                scenarios,
                evaluation_seeds=seeds,
                mode=mode,
                deterministic=deterministic,
            )
    except BaseException as error:
        bundle.update_details(
            {
                "last_evaluation": {
                    "status": "failed",
                    "failure_stage": failure_stage,
                    "error_type": type(error).__name__,
                }
            }
        )
        raise

    try:
        failure_stage = "protocol_identity"
        if _file_sha256(policy_path) != selected_policy_sha256:
            raise ValueError("Selected policy changed while evaluation was running.")
        completed_updates = _completed_updates(bundle.path)
        metrics_path = bundle.path / "metrics.jsonl"
        protocol = _evaluation_protocol(
            result,
            max_episodes=max_episodes,
            selected_policy=policy_path.relative_to(bundle.path.resolve()).as_posix(),
            selected_policy_sha256=selected_policy_sha256,
        )
        evaluation_id = fingerprint_json(protocol)
        report_relative_path = f"evaluations/{evaluation_id}.json"
        report = json_value(result, path="evaluation")
        assert isinstance(report, dict)
        report["schema_version"] = "1.0.0"
        report["evaluation_id"] = evaluation_id
        report["protocol"] = protocol
        report["run_identity"] = bundle.identity.to_document()
        immutable_report = bundle.path / report_relative_path
        if immutable_report.is_file():
            existing_report = json.loads(
                immutable_report.read_text(encoding="utf-8")
            )
            if _without_wall_times(existing_report) != _without_wall_times(report):
                raise ValueError(
                    "Existing immutable evaluation report differs for the "
                    "same protocol identity."
                )
            report = existing_report
    except BaseException as error:
        bundle.update_details(
            {
                "last_evaluation": {
                    "status": "failed",
                    "failure_stage": failure_stage,
                    "error_type": type(error).__name__,
                }
            }
        )
        raise
    try:
        tracking_state = json.loads(
            (bundle.path / "tracking.json").read_text(encoding="utf-8")
        )
        tracking = create_tracking_sink(
            bundle.path,
            mode=tracking_state["mode"],
            local_run_id=bundle.identity.fingerprint,
            local_sweep_id=tracking_state["local_sweep_id"],
            entity=tracking_state["entity"],
            project=tracking_state["project"],
            resolved_config=resolved_config_document(config),
        )
    except BaseException as error:
        bundle.update_details(
            {
                "last_evaluation": {
                    "status": "failed",
                    "failure_stage": "tracking_setup",
                    "error_type": type(error).__name__,
                }
            }
        )
        raise

    failure_stage = "metric_publication"
    try:
        metric_records = []
        seed_metric_values = []
        for seed_result in result.per_seed:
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

        failure_stage = "tracking_metrics"
        for seed, seed_metrics in seed_metric_values:
            tracking.log_evaluation(
                completed_updates,
                "test",
                seed_metrics,
                seed=seed,
                evaluation_id=evaluation_id,
            )
        tracking.log_evaluation(
            completed_updates,
            "test",
            aggregate_metrics(result.aggregate),
            seed=None,
            evaluation_id=evaluation_id,
            scope="aggregate",
        )

        failure_stage = "report_publication"
        if not immutable_report.is_file():
            write_json_document(immutable_report, report)
        # This explicit latest copy preserves the convenient stable path while
        # every protocol-specific report remains immutable and addressable.
        write_json_document(bundle.path / "evaluation.json", report)

        failure_stage = "tracking_report"
        tracking.log_artifact_metadata(
            f"evaluation_report_{evaluation_id}",
            {
                "path": report_relative_path,
                "evaluation_id": evaluation_id,
                "mode": result.mode,
                "seed_count": len(result.per_seed),
            },
        )
        failure_stage = "evaluation_metadata"
        bundle.update_details(
            {
                "last_evaluation": {
                    "status": "completed",
                    "evaluation_id": evaluation_id,
                    "report": report_relative_path,
                    "mode": result.mode,
                    "deterministic": result.deterministic,
                    "evaluation_seeds": list(result.evaluation_seeds),
                    "episode_count": result.aggregate.episode_count,
                }
            }
        )
    except BaseException as error:
        bundle.update_details(
            {
                "last_evaluation": {
                    "status": "failed",
                    "failure_stage": failure_stage,
                    "error_type": type(error).__name__,
                    "evaluation_id": evaluation_id,
                }
            }
        )
        raise
    finally:
        tracking.finish()
    print(
        f"Evaluation | mode={result.mode} | seeds={len(result.per_seed)} | "
        f"episodes={result.aggregate.episode_count} | "
        f"economic_cost_mean={result.aggregate.economic_cost_mean:.4f}"
    )
    print(f"Report: {bundle.path / report_relative_path}")
    return result


def _evaluation_protocol(
    result: EvaluationResult,
    *,
    max_episodes: int | None,
    selected_policy: str,
    selected_policy_sha256: str,
) -> dict[str, Any]:
    """Describe the policy, evaluator settings, and exact episode population."""
    return {
        "schema_version": "1.0.0",
        "mode": result.mode,
        "deterministic": result.deterministic,
        "information_set": result.information_set,
        "requested_max_episodes": max_episodes,
        "evaluation_seeds": list(result.evaluation_seeds),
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
            for seed_result in result.per_seed
        ],
    }


def _file_sha256(path: Path) -> str:
    """Hash the exact policy artifact bytes named by the protocol."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _without_wall_times(value: Any) -> Any:
    """Remove operational timing leaves before immutable-result comparison."""
    if isinstance(value, dict):
        return {
            name: _without_wall_times(item)
            for name, item in value.items()
            if name != "wall_time_seconds"
        }
    if isinstance(value, list):
        return [_without_wall_times(item) for item in value]
    return value


def _verify_run_compatibility(
    bundle: RunBundle,
    runtime: ExperimentRuntime,
) -> None:
    repository = Path(__file__).resolve().parents[3]
    source, _, _ = capture_source_provenance(
        repository,
        runtime_callables(runtime),
        config_path=runtime.resolved.config_path,
    )
    current = build_run_identity(
        runtime.resolved.algorithm.name,
        environment_document(
            runtime.metadata,
            runtime.env,
            runtime.resolved.algorithm.capabilities,
        ),
        shape_document(
            runtime.metadata,
            runtime.env,
            runtime.scenarios,
            runtime.resolved.config.episodes_per_batch,
        ),
        normalization_provenance(runtime.scenarios),
        resolved_config_document(runtime.resolved.config),
        dataset_provenance(runtime.scenarios),
        source,
    )
    fields = (
        "algorithm",
        "environment_fingerprint",
        "shape_fingerprint",
        "source_fingerprint",
        "dataset_fingerprint",
        "normalization_fingerprint",
        "config_fingerprint",
    )
    mismatches = [
        field
        for field in fields
        if getattr(current, field) != getattr(bundle.identity, field)
    ]
    if mismatches:
        raise ValueError(
            "Run evaluation compatibility mismatch: " + ", ".join(mismatches)
        )


def _resolve_config_path(run_dir: Path) -> Path:
    copied = run_dir / "config.py"
    if not copied.is_file():
        raise FileNotFoundError(
            "This run has no reconstructable config.py; train from a config "
            "file before evaluating by run directory."
        )
    return copied


def _completed_updates(run_dir: Path) -> int:
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    value = metadata["details"].get("completed_updates", 0)
    if type(value) is not int or value < 0:
        raise ValueError("Run metadata completed_updates must be non-negative.")
    return value


def _selected_policy_path(run_dir: Path) -> Path:
    selection_path = run_dir / "selection.json"
    if not selection_path.is_file():
        raise FileNotFoundError(
            f"Run selection record is unavailable: {selection_path}"
        )
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    relative = selection.get("policy")
    if not isinstance(relative, str) or not relative:
        raise ValueError("selection.json policy must be a non-empty path.")
    policy_path = (run_dir / relative).resolve()
    try:
        policy_path.relative_to(run_dir.resolve())
    except ValueError as error:
        raise ValueError("selection.json policy must remain inside the run.") from error
    if not policy_path.is_file():
        raise FileNotFoundError(f"Selected policy is unavailable: {policy_path}")
    return policy_path
