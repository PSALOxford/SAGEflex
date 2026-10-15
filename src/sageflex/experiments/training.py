"""Algorithm-independent chunked training and exact local resume."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from sageflex.algorithms.api import Learner, MetricsToTrack, TrainingResult
from sageflex.data.providers import EpisodeBatchIterator
from sageflex.data.profile_source import format_data_assignments
from sageflex.utils.config_loader import _build_config, load_config

from .artifacts import (
    CheckpointRecord,
    DatasetProvenance,
    MetricRecord,
    NormalizationProvenance,
    RunBundle,
    RestoredCheckpoint,
    RunnerCounters,
    EpisodeScheduleState,
    SeedRecord,
    SourceProvenance,
    append_metric,
    build_run_identity,
    environment_metadata_document,
    file_sha256,
    _fsync_directory,
    _OPERATIONAL_CONFIG_FIELDS,
    load_checkpoint,
    prune_resume_checkpoints,
    read_metrics,
    replace_evaluation_metrics,
    save_checkpoint,
    save_policy_artifact,
    truncate_metrics,
    write_json_document,
)
from .evaluator import EvaluationResult, aggregate_metrics, evaluate_policy
from .provenance import (
    capture_source_provenance,
    capture_runtime_provenance,
    dataset_provenance,
    environment_document,
    lockfile_record,
    normalization_provenance,
    resolved_config_document,
    collect_runtime_callables,
    shape_document,
    to_json_value,
)
from .runtime import ExperimentRuntime, build_experiment
from .tracking import (
    ExperimentTracker,
    _recorded_evaluation_events,
    create_experiment_tracker,
)


@dataclass(frozen=True, slots=True)
class _RunDocuments:
    """Identity-bound host records computed once per runtime."""

    environment: dict[str, Any]
    shapes: dict[str, Any]
    config: dict[str, Any]
    dataset: DatasetProvenance
    normalization: NormalizationProvenance
    source: SourceProvenance
    source_patch: bytes | None
    local_sources: dict[str, bytes]
    runtime: dict[str, Any]


@dataclass(frozen=True, slots=True)
class _ValidationSelection:
    """Regime-aware validation evidence for one training step."""

    constraint_mode: str
    step: int
    episode_return_mean: float | None
    economic_cost_mean: float
    normalized_constraint_violation: float
    feasibility_tolerance: float | None
    feasible: bool | None


@dataclass(frozen=True, slots=True)
class _ResumedTraining:
    """Checkpoint progress and its matching episode and metric history."""

    checkpoint: RestoredCheckpoint
    iterator: EpisodeBatchIterator
    metrics: np.ndarray
    best_validation: _ValidationSelection | None


def run_training(
    config: Any,
    *,
    config_path: str | Path | None = None,
    resume_from: str | Path | None = None,
    resume_options: Mapping[str, Any] | None = None,
    sweep_id: str | None = None,
    output_directory: str | Path | None = None,
    data_path: str | Path | None = None,
    saved_split_episode_ids: Mapping[str, Sequence[int]] | None = None,
) -> TrainingResult:
    """Train one experiment; resume options change operations, not saved source."""
    config_path = _verified_config_path(config, config_path)
    if resume_options:
        if resume_from is None:
            raise ValueError("resume_options requires resume_from (CLI: --resume).")
        unsupported = set(resume_options) - _OPERATIONAL_CONFIG_FIELDS
        if unsupported:
            raise ValueError(
                f"Unsupported resume options: {sorted(unsupported)}. "
                f"Allowed operational fields: {sorted(_OPERATIONAL_CONFIG_FIELDS)}."
            )
        # Reuse config validation without re-executing source with changed
        # globals. The original Python file remains the scientific contract.
        raw_config = {
            field.name: getattr(config, field.name)
            for field in fields(config)
            if field.init and field.name not in {"config_source_path", "_loaded_source_hashes"}
        }
        config = _build_config(
            type(config), {**raw_config, **resume_options},
            config_source_path=str(config_path),
            loaded_source_hashes=config._loaded_source_hashes,
        )
    return _run_training_with_verified_config(
        config,
        config_path=config_path,
        resume_from=resume_from,
        sweep_id=sweep_id,
        output_directory=output_directory,
        data_path=data_path,
        saved_split_episode_ids=saved_split_episode_ids,
    )


def _run_training_with_verified_config(
    config: Any,
    *,
    config_path: Path,
    resume_from: str | Path | None = None,
    sweep_id: str | None = None,
    output_directory: str | Path | None = None,
    data_path: str | Path | None = None,
    saved_split_episode_ids: Mapping[str, Sequence[int]] | None = None,
) -> TrainingResult:
    """Train a config whose source has already been verified by the caller."""
    if resume_from is not None and output_directory is not None:
        if Path(resume_from).resolve() != Path(output_directory).resolve():
            raise ValueError(
                "output_directory must match resume_from when both are supplied."
            )
    resume_bundle: RunBundle | None = None
    if resume_from is not None:
        if Path(resume_from).is_file():
            raise ValueError(
                "resume_from must be the run directory, not a checkpoint or "
                "policy file. Use 'sageflex train CONFIG --resume runs/RUN'."
            )
        resume_bundle = RunBundle.open(resume_from)
        resume_metadata = json.loads(
            (resume_bundle.path / "metadata.json").read_text(encoding="utf-8")
        )
        if resume_metadata["details"].get("status") == "completed":
            raise ValueError(
                f"Run is already completed; nothing to resume: {resume_bundle.path}"
            )
        if saved_split_episode_ids is None:
            dataset = json.loads(
                (resume_bundle.path / "dataset.json").read_text(encoding="utf-8")
            )["dataset"]
            saved_split_episode_ids = dataset["split_episode_ids"]
    with build_experiment(
        config,
        purpose="training",
        config_path=config_path,
        data_path=data_path,
        saved_split_episode_ids=saved_split_episode_ids,
    ) as runtime:
        learner = runtime.learner
        assert learner is not None
        print(format_data_assignments(
            runtime.episode_provider.data_assignments, max_targets=5,
        ))
        print("Full data assignments: run metadata.json -> details.data_assignments")
        print(
            "Episode data: Grain | "
            f"cache={'hit' if runtime.episode_provider.profile_cache_hit else 'built'} | "
            f"storage={runtime.episode_provider.data_storage} | "
            f"host={runtime.episode_provider.compact_bytes / (1024**2):.2f} MiB | "
            "batch="
            f"{runtime.episode_provider.episode_batch_bytes / (1024**2):.2f} MiB"
        )
        _print_numerical_precision(runtime.environment.network)

        documents = _build_run_documents(runtime)
        learner_state = learner.initialize(jax.random.PRNGKey(config.seed))
        iterator = runtime.episode_provider.batches(
            split="train",
            batch_size=config.num_parallel_envs,
            seed=config.training_episode_order_seed,
            shuffle=True,
            repeat=True,
        )
        completed_updates = 0
        sample_count = 0
        chunk_count = 0
        saved_training_metrics: np.ndarray | None = None
        best_validation: _ValidationSelection | None = None
        bundle = resume_bundle
        previous_learner_seconds = 0.0
        previous_validation_seconds_including_compile = 0.0
        previous_end_to_end_seconds = 0.0

        if resume_from is not None:
            assert bundle is not None
            previous_metadata = json.loads(
                (bundle.path / "metadata.json").read_text(encoding="utf-8")
            )
            previous_details = previous_metadata["details"]
            previous_learner_seconds = float(
                previous_details.get("learner_seconds", 0.0)
            )
            previous_validation_seconds_including_compile = float(
                previous_details.get("validation_seconds_including_compile", 0.0)
            )
            previous_end_to_end_seconds = float(
                previous_details.get("end_to_end_training_seconds", 0.0)
            )
            resumed = _restore_training_progress(
                runtime, documents, bundle, learner, learner_state, iterator
            )
            learner_state = resumed.checkpoint.learner_state
            completed_updates = resumed.checkpoint.runner.update_count
            sample_count = resumed.checkpoint.runner.sample_count
            chunk_count = resumed.checkpoint.runner.chunk_count
            iterator = resumed.iterator
            saved_training_metrics = resumed.metrics
            best_validation = resumed.best_validation

        if completed_updates == learner.total_updates:
            # A failure during validation/export can leave all updates saved.
            # Finish that run without replacing its metrics with a discarded update.
            assert saved_training_metrics is not None
            compile_seconds = 0.0
            initial_metrics = saved_training_metrics
            initial_episode_ids = ()
            metric_label = "Saved training"
            print("All training updates are saved; retrying finalization.")
        else:
            (
                compile_seconds,
                initial_metrics,
                initial_episode_ids,
                iterator,
            ) = _compile_first_update(
                learner, learner_state, iterator, runtime
            )
            print(f"JIT compilation: {compile_seconds:.2f}s")
            metric_label = "Initial policy" if completed_updates == 0 else "Resumed policy"
        _print_metrics(
            metric_label,
            completed_updates,
            learner.metric_names,
            initial_metrics,
        )

        created_bundle = bundle is None
        if created_bundle:
            bundle = _create_bundle(
                runtime,
                documents,
                compile_seconds=compile_seconds,
                output_directory=output_directory,
                learner=learner,
                initial_learner_state=jax.device_get(learner_state),
                iterator=iterator,
                initial_metrics=initial_metrics,
                initial_episode_ids=initial_episode_ids,
            )

        try:
            tracker = create_experiment_tracker(
                bundle.path,
                mode=config.tracking_mode,
                local_run_id=None,
                local_sweep_id=sweep_id,
                entity=config.tracking_entity,
                project=config.tracking_project,
                resolved_config=documents.config,
            )
        except Exception as error:
            bundle.update_details(
                {
                    "status": "failed",
                    "last_failure": {
                        "stage": "tracking_setup",
                        "error_type": type(error).__name__,
                    },
                }
            )
            iterator.close()
            raise
        try:
            if created_bundle:
                initial_metric_summary = _named_metrics(
                    learner.metric_names,
                    initial_metrics,
                )
                tracker.log_chunk(
                    0,
                    _select_metrics_to_track(
                        runtime.resolved.algorithm_definition.metrics_to_track,
                        initial_metric_summary,
                    ),
                )
        except BaseException as error:
            try:
                bundle.update_details(
                    {
                        "status": "failed",
                        "last_failure": {
                            "stage": "initial_tracking_log",
                            "error_type": type(error).__name__,
                        },
                    }
                )
            finally:
                try:
                    iterator.close()
                finally:
                    tracker.finish()
            raise

        interrupted = False
        gradient_warning_shown = False
        all_gradients_rejected_warning_shown = False
        training_start = time.perf_counter()
        learner_seconds_segment = 0.0
        validation_seconds_including_compile_segment = 0.0
        # Warm-up is diagnostic only. Until a new chunk commits, a resumed
        # run still reports the training metrics saved at its checkpoint.
        last_metrics = (
            initial_metrics if saved_training_metrics is None else saved_training_metrics
        )
        last_checkpoint_update = completed_updates
        failure_stage = "training_loop"
        try:
            if resume_from is not None and config.selection_strategy == "validation":
                failure_stage = "validation_tracking_recovery"
                resumed_records = _validation_records_for_step(
                    read_metrics(bundle.path / "metrics.jsonl"),
                    completed_updates,
                    config.constraint_mode,
                    config.validation_seeds,
                )
                if resumed_records:
                    _log_validation_tracking(
                        tracker,
                        bundle.path,
                        resumed_records,
                        constraint_mode=config.constraint_mode,
                        feasibility_tolerance=config.feasibility_tolerance,
                    )
            if config.selection_strategy == "validation":
                metrics_path = bundle.path / "metrics.jsonl"
                validation_records = (
                    read_metrics(metrics_path) if metrics_path.exists() else ()
                )
                resumed_boundary = resume_from is not None and (
                    chunk_count % config.validation_interval_chunks == 0
                    or completed_updates == learner.total_updates
                )
                validation_due = (
                    completed_updates == 0 or resumed_boundary
                ) and not _validation_step_complete(
                    validation_records,
                    completed_updates,
                    config.constraint_mode,
                    config.validation_seeds,
                )
            else:
                validation_due = False
            if validation_due:
                failure_stage = "validation"
                validation_start = time.perf_counter()
                try:
                    validation_result = _evaluate_validation(
                        runtime,
                        learner.build_policy(learner_state),
                        config.validation_seeds,
                    )
                finally:
                    validation_seconds_including_compile_segment += (
                        time.perf_counter() - validation_start
                    )
                best_validation = _publish_validation(
                    runtime,
                    learner,
                    learner_state,
                    bundle,
                    tracker,
                    validation_result,
                    completed_updates,
                    best_validation,
                )
            while completed_updates < learner.total_updates:
                failure_stage = "training_loop"
                requested = min(
                    config.updates_per_chunk,
                    learner.total_updates - completed_updates,
                )
                failure_stage = "learner"
                learner_start = time.perf_counter()
                try:
                    (
                        learner_state,
                        iterator,
                        chunk_rows,
                        chunk_episode_ids,
                        interrupted,
                    ) = _run_training_updates(
                        learner,
                        learner_state,
                        iterator,
                        runtime,
                        requested,
                        completed_updates,
                        log_each_update=config.log_each_update,
                    )
                    if not chunk_rows:
                        break

                    updates_completed_now = len(chunk_rows)
                    completed_updates += updates_completed_now
                    sample_count += (
                        updates_completed_now
                        * learner.steps_per_environment_per_update
                        * config.num_parallel_envs
                    )
                    chunk_count += 1
                    chunk_mean = jnp.mean(
                        jnp.stack(chunk_rows, axis=0), axis=0
                    )  # float32 (M,)
                    checkpoint_due = (
                        chunk_count % config.checkpoint_interval_chunks == 0
                        or completed_updates == learner.total_updates
                        or interrupted
                    )
                    validation_due = (
                        config.selection_strategy == "validation"
                        and (
                            chunk_count % config.validation_interval_chunks == 0
                            or completed_updates == learner.total_updates
                            or interrupted
                        )
                    )
                    if checkpoint_due:
                        host_state, last_metrics = jax.device_get(
                            (learner_state, chunk_mean)
                        )
                    else:
                        host_state = None
                        last_metrics = jax.device_get(chunk_mean)
                    last_metrics = np.asarray(last_metrics, dtype=np.float32)
                finally:
                    chunk_learner_seconds = time.perf_counter() - learner_start
                    learner_seconds_segment += chunk_learner_seconds
                failure_stage = "training_metric_publication"
                append_metric(
                    bundle.path / "metrics.jsonl",
                    MetricRecord(
                        kind="train",
                        split="train",
                        step=completed_updates,
                        sample_count=sample_count,
                        seed=config.seed,
                        episode_ids=_unique_episode_ids(chunk_episode_ids),
                        metrics=_named_metrics(learner.metric_names, last_metrics),
                        wall_time_seconds=chunk_learner_seconds,
                    ),
                )
                if checkpoint_due:
                    failure_stage = "checkpoint_publication"
                    assert host_state is not None
                    _save_resume_checkpoint(
                        bundle,
                        learner,
                        host_state,
                        iterator,
                        documents.normalization,
                        completed_updates,
                        sample_count,
                        chunk_count,
                        config,
                    )
                    last_checkpoint_update = completed_updates
                failure_stage = "training_tracking"
                training_metric_summary = _named_metrics(
                    learner.metric_names,
                    last_metrics,
                )
                (
                    gradient_warning_shown,
                    all_gradients_rejected_warning_shown,
                ) = _warn_about_rejected_environment_gradients(
                    training_metric_summary,
                    completed_updates,
                    updates_completed_now,
                    gradient_warning_shown,
                    all_gradients_rejected_warning_shown,
                )
                tracker.log_chunk(
                    completed_updates,
                    _select_metrics_to_track(
                        runtime.resolved.algorithm_definition.metrics_to_track,
                        training_metric_summary,
                    ),
                )
                if validation_due:
                    failure_stage = "validation"
                    validation_start = time.perf_counter()
                    try:
                        validation_result = _evaluate_validation(
                            runtime,
                            learner.build_policy(learner_state),
                            config.validation_seeds,
                        )
                    finally:
                        validation_seconds_including_compile_segment += (
                            time.perf_counter() - validation_start
                        )
                    best_validation = _publish_validation(
                        runtime,
                        learner,
                        learner_state,
                        bundle,
                        tracker,
                        validation_result,
                        completed_updates,
                        best_validation,
                    )
                _print_metrics(
                    "Training",
                    completed_updates,
                    learner.metric_names,
                    last_metrics,
                )
                if interrupted:
                    break

            if last_checkpoint_update != completed_updates:
                failure_stage = "checkpoint_publication"
                host_state = jax.device_get(learner_state)
                _save_resume_checkpoint(
                    bundle,
                    learner,
                    host_state,
                    iterator,
                    documents.normalization,
                    completed_updates,
                    sample_count,
                    chunk_count,
                    config,
                )
        except BaseException as error:
            try:
                segment_seconds = time.perf_counter() - training_start
                bundle.update_details(
                    {
                        "status": "failed",
                        "last_failure": {
                            "stage": failure_stage,
                            "error_type": type(error).__name__,
                        },
                        **_cumulative_timing_details(
                            previous_learner_seconds=(previous_learner_seconds),
                            previous_validation_seconds=(
                                previous_validation_seconds_including_compile
                            ),
                            previous_end_to_end_seconds=(previous_end_to_end_seconds),
                            learner_seconds_segment=learner_seconds_segment,
                            validation_seconds_segment=(
                                validation_seconds_including_compile_segment
                            ),
                            end_to_end_seconds_segment=segment_seconds,
                        ),
                    }
                )
            finally:
                tracker.finish()
            raise
        finally:
            iterator.close()

        segment_seconds = _finalize_training(
            runtime=runtime,
            bundle=bundle,
            learner_state=learner_state,
            tracker=tracker,
            completed_updates=completed_updates,
            sample_count=sample_count,
            best_validation=best_validation,
            interrupted=interrupted,
            resumed=resume_from is not None,
            training_start=training_start,
            compile_seconds=compile_seconds,
            previous_learner_seconds=previous_learner_seconds,
            previous_validation_seconds_including_compile=(
                previous_validation_seconds_including_compile
            ),
            previous_end_to_end_seconds=previous_end_to_end_seconds,
            learner_seconds_segment=learner_seconds_segment,
            validation_seconds_including_compile_segment=(
                validation_seconds_including_compile_segment
            ),
        )
        print(
            f"Training {'interrupted' if interrupted else 'completed'}: "
            f"{completed_updates}/{learner.total_updates} updates in "
            f"{segment_seconds:.2f}s"
        )
        if all_gradients_rejected_warning_shown:
            print(
                "WARNING: This run segment includes updates with no usable "
                "environment gradients. Completion does not imply successful "
                "learning; review invalid_environment_gradient_fraction in metrics.jsonl.",
                file=sys.stderr,
                flush=True,
            )
        print(f"Run bundle: {bundle.path}")
        return TrainingResult(
            run_directory=bundle.path,
            completed_updates=completed_updates,
            metric_summary=_named_metrics(learner.metric_names, last_metrics),
            interrupted=interrupted,
        )


def _finalize_training(
    *,
    runtime: ExperimentRuntime,
    bundle: RunBundle,
    learner_state: Any,
    tracker: ExperimentTracker,
    completed_updates: int,
    sample_count: int,
    best_validation: _ValidationSelection | None,
    interrupted: bool,
    resumed: bool,
    training_start: float,
    compile_seconds: float,
    previous_learner_seconds: float,
    previous_validation_seconds_including_compile: float,
    previous_end_to_end_seconds: float,
    learner_seconds_segment: float,
    validation_seconds_including_compile_segment: float,
) -> float:
    """Publish inference policy and run status, including failed finalization."""
    learner = runtime.learner
    assert learner is not None
    config = runtime.resolved.config
    failure_stage = "final_policy_export"
    try:
        # Export only inference parameters; optimizer and RNG state remain
        # in the resumable checkpoint.
        policy_artifact = learner.export_policy(
            learner_state, runtime.environment_metadata,
        )
        failure_stage = "final_policy_publication"
        save_policy_artifact(
            bundle.path / "policies" / "final.msgpack",
            policy_artifact,
            environment_metadata=environment_metadata_document(runtime.environment_metadata),
        )
        failure_stage = "final_policy_tracking"
        tracker.log_artifact_metadata(
            "final_policy",
            {
                "path": "policies/final.msgpack",
                "format": "sageflex-policy-v1",
                "completed_updates": completed_updates,
            },
        )
        if config.selection_strategy == "final":
            failure_stage = "selection_publication"
            write_json_document(
                bundle.path / "selection.json",
                {
                    "schema_version": "1.0.0",
                    "strategy": "final",
                    "constraint_mode": config.constraint_mode,
                    "rule": "final_training_checkpoint",
                    "split": "train",
                    "metric": None,
                    "score": None,
                    "step": completed_updates,
                    "policy": "policies/final.msgpack",
                },
            )
        elif best_validation is None:
            raise RuntimeError(
                "Validation selection completed without a selected policy."
            )

        failure_stage = "final_metadata"
        segment_seconds = time.perf_counter() - training_start
        timing_details = _cumulative_timing_details(
            previous_learner_seconds=previous_learner_seconds,
            previous_validation_seconds=(
                previous_validation_seconds_including_compile
            ),
            previous_end_to_end_seconds=previous_end_to_end_seconds,
            learner_seconds_segment=learner_seconds_segment,
            validation_seconds_segment=(
                validation_seconds_including_compile_segment
            ),
            end_to_end_seconds_segment=segment_seconds,
        )
        learner_seconds = timing_details["learner_seconds"]
        final_details = {
            "status": "interrupted" if interrupted else "completed",
            **timing_details,
            "completed_updates": completed_updates,
            "sample_count": sample_count,
            "environment_steps_per_second": (
                sample_count / learner_seconds if learner_seconds else 0.0
            ),
            "profile_cache_hit": runtime.episode_provider.profile_cache_hit,
            "data_storage": runtime.episode_provider.data_storage,
            "host_compact_bytes": runtime.episode_provider.compact_bytes,
            "episode_batch_bytes": runtime.episode_provider.episode_batch_bytes,
            "resumed": resumed,
            "selection": (
                _validation_selection_document(
                    best_validation,
                    config.validation_seeds,
                    policy=None,
                )
                if best_validation is not None
                else {
                    "split": "train",
                    "strategy": "final",
                    "constraint_mode": config.constraint_mode,
                    "metric": None,
                    "score": None,
                    "step": completed_updates,
                }
            ),
        }
        if resumed:
            final_details["last_resume_compile_seconds"] = compile_seconds
            final_details["last_resume_learner_seconds"] = learner_seconds_segment
            final_details["last_resume_validation_seconds_including_compile"] = (
                validation_seconds_including_compile_segment
            )
            final_details["last_resume_end_to_end_seconds"] = segment_seconds
        bundle.update_details(final_details)
    except BaseException as error:
        failed_segment_seconds = time.perf_counter() - training_start
        bundle.update_details(
            {
                "status": "failed",
                "last_failure": {
                    "stage": failure_stage,
                    "error_type": type(error).__name__,
                },
                **_cumulative_timing_details(
                    previous_learner_seconds=previous_learner_seconds,
                    previous_validation_seconds=(
                        previous_validation_seconds_including_compile
                    ),
                    previous_end_to_end_seconds=previous_end_to_end_seconds,
                    learner_seconds_segment=learner_seconds_segment,
                    validation_seconds_segment=(
                        validation_seconds_including_compile_segment
                    ),
                    end_to_end_seconds_segment=failed_segment_seconds,
                ),
            }
        )
        raise
    finally:
        tracker.finish()
    return segment_seconds


def _restore_training_progress(
    runtime: ExperimentRuntime,
    documents: _RunDocuments,
    bundle: RunBundle,
    learner: Learner,
    learner_state: Any,
    iterator: EpisodeBatchIterator,
) -> _ResumedTraining:
    """Restore the checkpoint, then align data order and metrics to its step."""
    config = runtime.resolved.config
    current_identity = build_run_identity(
        runtime.resolved.algorithm_definition.name,
        documents.environment,
        documents.shapes,
        documents.normalization,
        documents.config,
        documents.dataset,
        documents.source,
    )
    checkpoint_path = _latest_checkpoint(bundle.path)
    restored = load_checkpoint(
        checkpoint_path,
        expected_identity=current_identity,
        deserialize_learner=lambda payload: learner.restore_state(
            learner_state, payload
        ),
    )
    bundle.update_details({
        "last_resume_operational_config": {
            name: documents.config[name]
            for name in sorted(_OPERATIONAL_CONFIG_FIELDS)
        },
    })
    completed_updates = restored.runner.update_count
    iterator.close()
    iterator = runtime.episode_provider.restore_batches(
        restored.episode_schedule.to_snapshot()
    )
    metrics_path = bundle.path / "metrics.jsonl"
    if not metrics_path.exists():
        raise FileNotFoundError(
            f"Resumable run has no metrics file: {metrics_path}"
        )
    truncate_metrics(metrics_path, max_step=completed_updates)
    saved_records = read_metrics(metrics_path)
    last_training = next(
        record for record in reversed(saved_records) if record.kind == "train"
    )
    saved_training_metrics = np.asarray(
        [last_training.metrics[name] for name in learner.metric_names],
        dtype=np.float32,
    )
    best_validation = _best_validation(
        saved_records,
        config.constraint_mode,
        config.feasibility_tolerance,
        config.validation_seeds,
    )
    if best_validation is not None:
        _write_validation_selection(
            bundle,
            best_validation,
            config.validation_seeds,
        )
    print(f"Resuming {bundle.path} after {completed_updates} updates.")

    return _ResumedTraining(restored, iterator, saved_training_metrics, best_validation)


def _cumulative_timing_details(
    *,
    previous_learner_seconds: float,
    previous_validation_seconds: float,
    previous_end_to_end_seconds: float,
    learner_seconds_segment: float,
    validation_seconds_segment: float,
    end_to_end_seconds_segment: float,
) -> dict[str, float]:
    """Accumulate actual work across successful and failed resume segments."""
    learner_seconds = previous_learner_seconds + learner_seconds_segment
    validation_seconds = previous_validation_seconds + validation_seconds_segment
    end_to_end_seconds = previous_end_to_end_seconds + end_to_end_seconds_segment
    return {
        "steady_seconds": learner_seconds,
        "learner_seconds": learner_seconds,
        "validation_seconds_including_compile": validation_seconds,
        "runner_seconds": max(
            0.0,
            end_to_end_seconds - learner_seconds - validation_seconds,
        ),
        "end_to_end_training_seconds": end_to_end_seconds,
    }


def _compile_first_update(
    learner: Learner,
    learner_state: Any,
    iterator: EpisodeBatchIterator,
    runtime: ExperimentRuntime,
) -> tuple[float, np.ndarray, tuple[int, ...], EpisodeBatchIterator]:
    """Compile one update, then restore the unconsumed episode schedule."""
    snapshot = iterator.snapshot()
    episode_batch = next(iterator)
    started = time.perf_counter()
    updated_state, training_metrics = learner.update(
        learner_state, episode_batch.profiles
    )
    # Include the full update in compilation timing without copying its
    # optimizer or replay buffers to the host just to discard them.
    jax.block_until_ready(updated_state)
    host_metrics = jax.device_get(training_metrics.metric_values)
    compile_seconds = time.perf_counter() - started
    iterator.close()
    restored = runtime.episode_provider.restore_batches(snapshot)
    episode_ids = _unique_episode_ids(
        tuple(
            episode_metadata.source_block_id
            for episode_metadata in episode_batch.metadata
        )
    )
    return (
        compile_seconds,
        np.asarray(host_metrics, dtype=np.float32),
        episode_ids,
        restored,
    )


def _run_training_updates(
    learner: Learner,
    learner_state: Any,
    iterator: EpisodeBatchIterator,
    runtime: ExperimentRuntime,
    update_count: int,
    completed_updates_before_chunk: int,
    *,
    log_each_update: bool,
) -> tuple[Any, EpisodeBatchIterator, list[jax.Array], tuple[int, ...], bool]:
    """Run one transactional chunk while retaining only small metric vectors."""
    chunk_state = learner_state
    chunk_snapshot = iterator.snapshot()
    metric_rows: list[jax.Array] = []
    episode_ids: list[int] = []
    interrupted = False
    for update_offset in range(update_count):
        try:
            episode_batch = next(iterator)
            next_state, training_metrics = learner.update(
                learner_state, episode_batch.profiles
            )
        except KeyboardInterrupt:
            iterator.close()
            iterator = runtime.episode_provider.restore_batches(chunk_snapshot)
            return chunk_state, iterator, [], (), True
        learner_state = next_state
        metric_rows.append(training_metrics.metric_values)  # float32 (M,)
        episode_ids.extend(
            episode_metadata.source_block_id
            for episode_metadata in episode_batch.metadata
        )
        if log_each_update:
            host_metrics = np.asarray(
                jax.device_get(training_metrics.metric_values),
                dtype=np.float32,
            )
            _print_metrics(
                "Debug update",
                completed_updates_before_chunk + update_offset + 1,
                learner.metric_names,
                host_metrics,
            )
    return (
        learner_state,
        iterator,
        metric_rows,
        tuple(episode_ids),
        interrupted,
    )


def _verified_config_path(
    config: Any,
    config_path: str | Path | None,
) -> Path:
    """Require copied Python source to reconstruct the exact resolved config."""
    candidate = config_path or getattr(config, "config_source_path", None)
    if candidate is None:
        raise ValueError(
            "Training requires a config loaded from a Python file, or an "
            "explicit config_path, so the run can be evaluated later."
        )
    source = Path(candidate).resolve()
    for loaded_path, loaded_hash in config._loaded_source_hashes.items():
        if not Path(loaded_path).is_file() or file_sha256(loaded_path) != loaded_hash:
            raise ValueError(
                f"Source changed since load_config: {loaded_path}. "
                "Call load_config again before training so the executed code "
                "matches the source saved in the run."
            )
    reconstructed = load_config(str(source))
    expected = resolved_config_document(config)
    actual = resolved_config_document(reconstructed)
    if actual != expected:
        raise ValueError(
            "config_path does not reconstruct the supplied resolved config."
        )
    return source


def _evaluate_validation(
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


def _publish_validation(
    runtime: ExperimentRuntime,
    learner: Learner,
    learner_state: Any,
    bundle: RunBundle,
    tracker: ExperimentTracker,
    evaluation_result: EvaluationResult,
    step: int,
    previous_best: _ValidationSelection | None,
) -> _ValidationSelection:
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
    candidate = _selection_from_records(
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
    _log_validation_tracking(
        tracker,
        bundle.path,
        records,
        constraint_mode=config.constraint_mode,
        feasibility_tolerance=config.feasibility_tolerance,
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
    _write_validation_selection(
        bundle,
        candidate,
        tuple(seed_result.seed for seed_result, _ in seed_rows),
    )
    return candidate


def _best_validation(
    records: tuple[MetricRecord, ...],
    constraint_mode: str,
    feasibility_tolerance: float | None,
    validation_seeds: tuple[int, ...],
) -> _ValidationSelection | None:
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
    candidates: list[_ValidationSelection] = []
    for step, rows in grouped.items():
        complete_records = _validation_records_for_step(
            tuple(rows),
            step,
            constraint_mode,
            validation_seeds,
        )
        if not complete_records:
            continue
        candidates.append(
            _selection_from_records(
                complete_records,
                constraint_mode,
                feasibility_tolerance,
            )
        )
    if not candidates:
        return None
    return min(candidates, key=_selection_key)


def _validation_records_for_step(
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


def _validation_step_complete(
    records: tuple[MetricRecord, ...],
    step: int,
    constraint_mode: str,
    validation_seeds: tuple[int, ...],
) -> bool:
    return bool(
        _validation_records_for_step(
            records,
            step,
            constraint_mode,
            validation_seeds,
        )
    )


def _log_validation_tracking(
    tracker: ExperimentTracker,
    run_directory: Path,
    records: tuple[MetricRecord, ...],
    *,
    constraint_mode: str,
    feasibility_tolerance: float | None,
) -> None:
    """Idempotently mirror only the validation selection summary."""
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

    def already_recorded(
        *,
        scope: str,
        seed: int | None,
        scalars: Mapping[str, float],
    ) -> bool:
        expected = {name: float(value) for name, value in scalars.items()}
        return any(
            event["scope"] == scope
            and event["seed"] == seed
            and event["scalars"] == expected
            for event in existing
        )

    selection = _selection_from_records(
        records,
        constraint_mode,
        feasibility_tolerance,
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
    if not already_recorded(scope="aggregate", seed=None, scalars=summary):
        tracker.log_evaluation(
            step,
            "validation",
            summary,
            seed=None,
            scope="aggregate",
        )


def _selection_from_records(
    records: tuple[MetricRecord, ...],
    constraint_mode: str,
    feasibility_tolerance: float | None,
) -> _ValidationSelection:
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
        return _ValidationSelection(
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
    return _ValidationSelection(
        constraint_mode="hard",
        step=step,
        episode_return_mean=None,
        economic_cost_mean=cost,
        normalized_constraint_violation=worst_violation,
        feasibility_tolerance=feasibility_tolerance,
        feasible=worst_violation <= feasibility_tolerance,
    )


def _selection_key(selection: _ValidationSelection) -> tuple[float, ...]:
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


def _write_validation_selection(
    bundle: RunBundle,
    selection: _ValidationSelection,
    validation_seeds: tuple[int, ...],
) -> None:
    policy = f"policies/validation_{selection.step:08d}.msgpack"
    if not (bundle.path / policy).is_file():
        raise FileNotFoundError(
            f"Validation-selected policy is unavailable: {bundle.path / policy}"
        )
    write_json_document(
        bundle.path / "selection.json",
        _validation_selection_document(selection, validation_seeds, policy=policy),
    )


def _validation_selection_document(
    selection: _ValidationSelection,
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


def _build_run_documents(runtime: ExperimentRuntime) -> _RunDocuments:
    repository = Path(__file__).resolve().parents[3]
    source, source_patch, local_sources = capture_source_provenance(
        repository,
        collect_runtime_callables(runtime),
        config_path=runtime.resolved.config_path,
    )
    runtime_document = capture_runtime_provenance()
    runtime_document["lockfile"] = lockfile_record(repository)
    return _RunDocuments(
        environment=environment_document(
            runtime.environment_metadata,
            runtime.environment,
        ),
        shapes=shape_document(
            runtime.environment_metadata,
            runtime.environment,
            runtime.episode_provider,
            runtime.resolved.config.num_parallel_envs,
        ),
        config=resolved_config_document(runtime.resolved.config),
        dataset=dataset_provenance(runtime.episode_provider),
        normalization=normalization_provenance(runtime.episode_provider),
        source=source,
        source_patch=source_patch,
        local_sources=local_sources,
        runtime=runtime_document,
    )


def _create_bundle(
    runtime: ExperimentRuntime,
    documents: _RunDocuments,
    *,
    compile_seconds: float,
    output_directory: str | Path | None,
    learner: Learner,
    initial_learner_state: Any,
    iterator: EpisodeBatchIterator,
    initial_metrics: np.ndarray,
    initial_episode_ids: tuple[int, ...],
) -> RunBundle:
    """Atomically publish a bundle that is resumable from update zero."""
    config = runtime.resolved.config
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    label = config.run_name or (
        f"{config.algorithm_name}_{config.environment.__name__}"
    )
    path = (
        Path(config.runs_directory) / f"{timestamp}_{label}"
        if output_directory is None
        else Path(output_directory)
    )
    if path.exists():
        raise FileExistsError(f"Run bundle already exists: {path}")
    repository = Path(__file__).resolve().parents[3]
    source_config_path: str | None = None
    if runtime.resolved.config_path is not None:
        try:
            source_config_path = runtime.resolved.config_path.relative_to(
                repository
            ).as_posix()
        except ValueError:
            source_config_path = None
    config_text = (
        runtime.resolved.config_path.read_text(encoding="utf-8")
        if runtime.resolved.config_path is not None
        else None
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    staging_root = Path(
        tempfile.mkdtemp(
            prefix=f".{path.name}.",
            suffix=".initializing",
            dir=path.parent,
        )
    )
    try:
        staged_bundle = RunBundle.create(
            staging_root / "run",
            algorithm=runtime.resolved.algorithm_definition.name,
            environment=documents.environment,
            shapes=documents.shapes,
            normalization=documents.normalization,
            resolved_config=documents.config,
            dataset=documents.dataset,
            source=documents.source,
            seeds=SeedRecord(
                training=config.seed,
                training_episode_order=config.training_episode_order_seed,
                evaluation_action=config.evaluation_seed,
                evaluation_environment=config.evaluation_seed,
                independent_run=config.seed,
                validation=config.validation_seeds,
            ),
            runtime=documents.runtime,
            details={
                "status": "running",
                "compile_seconds": compile_seconds,
                "profile_cache_hit": runtime.episode_provider.profile_cache_hit,
                "data_storage": runtime.episode_provider.data_storage,
                "source_config_path": source_config_path,
                "data_assignments": to_json_value(runtime.episode_provider.data_assignments),
            },
            config_text=config_text,
            tracked_source_patch=documents.source_patch,
            local_sources=documents.local_sources,
        )
        append_metric(
            staged_bundle.path / "metrics.jsonl",
            MetricRecord(
                kind="train",
                split="train",
                step=0,
                sample_count=0,
                seed=config.seed,
                episode_ids=initial_episode_ids,
                metrics=_named_metrics(learner.metric_names, initial_metrics),
                wall_time_seconds=compile_seconds,
            ),
        )
        _save_resume_checkpoint(
            staged_bundle,
            learner,
            initial_learner_state,
            iterator,
            documents.normalization,
            completed_updates=0,
            sample_count=0,
            chunk_count=0,
            config=config,
        )
        os.rename(staged_bundle.path, path)
        _fsync_directory(path.parent)
        return RunBundle(path=path, identity=staged_bundle.identity)
    finally:
        if staging_root.exists():
            shutil.rmtree(staging_root)


def _save_resume_checkpoint(
    bundle: RunBundle,
    learner: Learner,
    host_state: Any,
    iterator: EpisodeBatchIterator | None,
    normalization: NormalizationProvenance,
    completed_updates: int,
    sample_count: int,
    chunk_count: int,
    config: Any,
) -> None:
    if iterator is None:
        raise RuntimeError(
            "Checkpoint publication requires an episode batch iterator."
        )
    checkpoint = CheckpointRecord(
        identity=bundle.identity,
        learner_bytes=learner.serialize_state(host_state),
        runner=RunnerCounters(
            update_count=completed_updates,
            sample_count=sample_count,
            chunk_count=chunk_count,
            schedules={
                "learning_rate": config.learning_rate,
                "updates_per_chunk": config.updates_per_chunk,
                "checkpoint_interval_chunks": config.checkpoint_interval_chunks,
            },
        ),
        episode_schedule=EpisodeScheduleState.from_snapshot(iterator.snapshot()),
        normalization=normalization,
    )
    save_checkpoint(
        bundle.path / "checkpoints" / f"resume_{completed_updates:08d}.msgpack",
        checkpoint,
    )
    if config.max_resume_checkpoints is not None:
        prune_resume_checkpoints(
            bundle.path, bundle.identity, keep=config.max_resume_checkpoints,
        )


def _latest_checkpoint(run_directory: Path) -> Path:
    checkpoints = tuple((run_directory / "checkpoints").glob("resume_*.msgpack"))
    if not checkpoints:
        raise FileNotFoundError(f"No resumable checkpoint found in {run_directory}.")
    numbered = tuple((path.stem.removeprefix("resume_"), path) for path in checkpoints)
    if any(
        not step.isdigit() or step != f"{int(step):08d}"
        for step, _ in numbered
    ):
        raise ValueError(f"Run {run_directory} contains an invalid checkpoint filename.")
    return max(numbered, key=lambda item: int(item[0]))[1]


def _named_metrics(names: tuple[str, ...], values: np.ndarray) -> dict[str, float]:
    if values.shape != (len(names),):
        raise ValueError(
            f"Metric vector has shape {values.shape}, expected {(len(names),)}."
        )
    return {name: float(values[index]) for index, name in enumerate(names)}


def _select_metrics_to_track(
    metrics_to_track: MetricsToTrack,
    metrics: Mapping[str, float],
) -> dict[str, float]:
    """Select the tracking curves declared by the algorithm definition."""
    return metrics_to_track.select(metrics)


def _unique_episode_ids(values: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(dict.fromkeys(values))


def _print_numerical_precision(network: Any) -> None:
    """Show the declared solver boundary and the effective JAX x64 state."""
    precision = getattr(network, "numeric_precision", None)
    if precision is None:
        network_text = "unreported"
    else:
        solver_dtypes = precision.solver_real_dtype
        if precision.solver_complex_dtype is not None:
            solver_dtypes += f"/{precision.solver_complex_dtype}"
        network_text = (
            f"{precision.boundary_input_dtype}->{solver_dtypes}->"
            f"{precision.boundary_output_dtype}"
        )
    print(
        "Numerics: "
        f"network={network_text} | jax_x64={bool(jax.config.jax_enable_x64)}"
    )


def _print_metrics(
    label: str,
    step: int,
    names: tuple[str, ...],
    values: np.ndarray,
) -> None:
    rendered = " | ".join(
        f"{name}={float(values[index]):.4f}" for index, name in enumerate(names)
    )
    print(f"{label} | step={step} | {rendered}")


def _warn_about_rejected_environment_gradients(
    training_metric_summary: dict[str, float],
    completed_updates: int,
    updates_completed_now: int,
    gradient_warning_shown: bool,
    all_gradients_rejected_warning_shown: bool,
) -> tuple[bool, bool]:
    """Report rejected gradients once per severity; return the shown flags."""
    invalid_gradient_fraction = training_metric_summary.get(
        "invalid_environment_gradient_fraction", 0.0
    )
    # Float32 means can round an all-rejected batch slightly below 1.
    if (
        invalid_gradient_fraction >= 1.0 - np.finfo(np.float32).eps
        and not all_gradients_rejected_warning_shown
    ):
        print(
            "\nCRITICAL WARNING: ALL ENVIRONMENT GRADIENTS REJECTED\n"
            f"Updates {completed_updates - updates_completed_now + 1}"
            f"-{completed_updates}: every rollout row was rejected. "
            "There was no usable environment-gradient learning signal "
            "in this chunk. Do not interpret run completion as "
            "successful training.\n"
            "Training will continue and save diagnostics/checkpoints. "
            "Inspect solver convergence, custom action gradients, "
            "and invalid_environment_gradient_fraction in metrics.jsonl. "
            "Consider SpineAX/cuDSS on supported NVIDIA GPUs "
            "(CUDA 13 + cuda13-spineax; distribution requires "
            "implicit_zbus); this does not guarantee convergence or "
            "finite gradients. No solver is switched automatically. "
            "See docs/reproducibility/power-flow-solvers.md.\n",
            file=sys.stderr,
            flush=True,
        )
        all_gradients_rejected_warning_shown = True
        gradient_warning_shown = True
    elif invalid_gradient_fraction > 0.0 and not gradient_warning_shown:
        print(
            "WARNING: Skipped environment-gradient rollout rows "
            f"({invalid_gradient_fraction:.2%} in this chunk): "
            "forward solver failure or non-finite action gradients. "
            "For iterative power-flow linear solves, consider "
            "SpineAX/cuDSS for improved linear-solve robustness "
            "on supported NVIDIA GPUs (CUDA 13 + cuda13-spineax; "
            "distribution requires implicit_zbus). This does not "
            "guarantee convergence or finite gradients. "
            "See docs/reproducibility/power-flow-solvers.md. "
            "Further fractions remain in metrics.jsonl."
        )
        gradient_warning_shown = True
    return gradient_warning_shown, all_gradients_rejected_warning_shown
