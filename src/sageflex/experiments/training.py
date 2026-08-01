"""Algorithm-independent chunked training and exact local resume."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from sageflex.algorithms.api import Learner, TrainResult
from sageflex.data.providers import ScenarioIterator
from sageflex.utils.config_loader import load_config

from .artifacts import (
    CheckpointEnvelope,
    DatasetProvenance,
    MetricRecord,
    NormalizationProvenance,
    RunBundle,
    RunnerCounters,
    ScenarioState,
    SeedRecord,
    SourceProvenance,
    append_metric,
    build_run_identity,
    capture_runtime_provenance,
    capture_source_provenance,
    environment_metadata_document,
    _fsync_directory,
    load_checkpoint,
    read_metrics,
    save_checkpoint,
    save_policy_artifact,
    truncate_metrics,
    write_json_document,
)
from .evaluator import aggregate_metrics, evaluate_policy
from .provenance import (
    dataset_provenance,
    environment_document,
    lockfile_record,
    normalization_provenance,
    resolved_config_document,
    runtime_callables,
    shape_document,
)
from .runtime import ExperimentRuntime, build_experiment
from .tracking import create_tracking_sink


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


def run_training(
    config: Any,
    *,
    config_path: str | Path | None = None,
    resume_from: str | Path | None = None,
    sweep_id: str | None = None,
    output_directory: str | Path | None = None,
    split_episode_ids: Mapping[str, Sequence[int]] | None = None,
) -> TrainResult:
    """Train one experiment into a versioned run directory, without globals."""
    config_path = _verified_config_path(config, config_path)
    return _run_training_with_verified_config(
        config,
        config_path=config_path,
        resume_from=resume_from,
        sweep_id=sweep_id,
        output_directory=output_directory,
        split_episode_ids=split_episode_ids,
    )


def _run_training_with_verified_config(
    config: Any,
    *,
    config_path: Path,
    resume_from: str | Path | None = None,
    sweep_id: str | None = None,
    output_directory: str | Path | None = None,
    split_episode_ids: Mapping[str, Sequence[int]] | None = None,
) -> TrainResult:
    """Train a config whose source has already been verified by the caller."""
    if resume_from is not None and output_directory is not None:
        if Path(resume_from).resolve() != Path(output_directory).resolve():
            raise ValueError(
                "output_directory must match resume_from when both are supplied."
            )
    resume_bundle: RunBundle | None = None
    if resume_from is not None:
        resume_bundle = RunBundle.open(resume_from)
        resume_metadata = json.loads(
            (resume_bundle.path / "metadata.json").read_text(encoding="utf-8")
        )
        if resume_metadata["details"].get("status") == "completed":
            raise ValueError(
                f"Run is already completed; nothing to resume: {resume_bundle.path}"
            )
        if split_episode_ids is None:
            dataset = json.loads(
                (resume_bundle.path / "dataset.json").read_text(encoding="utf-8")
            )["dataset"]
            split_episode_ids = dataset["split_episode_ids"]
    with build_experiment(
        config,
        purpose="training",
        config_path=config_path,
        split_episode_ids=split_episode_ids,
    ) as runtime:
        learner = runtime.learner
        assert learner is not None
        print(runtime.scenarios.assignment_summary)
        print(
            "Episode data: Grain | "
            f"cache={'hit' if runtime.scenarios.profile_cache_hit else 'built'} | "
            f"storage={runtime.scenarios.data_storage} | "
            f"host={runtime.scenarios.compact_bytes / (1024**2):.2f} MiB | "
            "batch="
            f"{runtime.scenarios.episode_batch_bytes / (1024**2):.2f} MiB"
        )

        documents = _build_run_documents(runtime)
        learner_state = learner.init(jax.random.PRNGKey(config.seed))
        iterator = runtime.scenarios.batches(
            split="train",
            batch_size=config.episodes_per_batch,
            seed=config.seed,
            shuffle=True,
            repeat=True,
        )
        completed_updates = 0
        sample_count = 0
        chunk_count = 0
        best_validation: tuple[float, int] | None = None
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
            current_identity = build_run_identity(
                runtime.resolved.algorithm.name,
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
            learner_state = restored.learner_state
            completed_updates = restored.runner.update_count
            sample_count = restored.runner.sample_count
            chunk_count = restored.runner.chunk_count
            iterator.close()
            iterator = runtime.scenarios.restore_batches(
                restored.scenario.to_snapshot()
            )
            metrics_path = bundle.path / "metrics.jsonl"
            if not metrics_path.exists():
                raise FileNotFoundError(
                    f"Resumable run has no metrics file: {metrics_path}"
                )
            truncate_metrics(metrics_path, max_step=completed_updates)
            best_validation = _best_validation(
                read_metrics(metrics_path),
                config.selection_metric,
                config.selection_direction,
            )
            if best_validation is not None:
                _write_validation_selection(
                    bundle,
                    best_validation,
                    config.selection_metric,
                    config.selection_direction,
                )
            print(f"Resuming {bundle.path} after {completed_updates} updates.")

        compile_seconds, initial_metrics, initial_episode_ids, iterator = _warmup(
            learner,
            learner_state,
            iterator,
            runtime,
        )
        print(f"JIT compilation: {compile_seconds:.2f}s")
        _print_metrics(
            "Initial policy" if completed_updates == 0 else "Resumed policy",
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
            tracking = create_tracking_sink(
                bundle.path,
                mode=config.tracking_mode,
                local_run_id=bundle.identity.fingerprint,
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
                tracking.log_chunk(
                    0,
                    _metric_dict(learner.metric_names, initial_metrics),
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
                    tracking.finish()
            raise

        interrupted = False
        training_start = time.perf_counter()
        learner_seconds_segment = 0.0
        validation_seconds_including_compile_segment = 0.0
        last_metrics = initial_metrics
        last_checkpoint_update = completed_updates
        failure_stage = "training_loop"
        try:
            while completed_updates < learner.num_updates:
                failure_stage = "training_loop"
                requested = min(
                    config.chunk_updates,
                    learner.num_updates - completed_updates,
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
                    ) = _learn_updates(
                        learner,
                        learner_state,
                        iterator,
                        runtime,
                        requested,
                        completed_updates,
                        debug_per_update=config.debug_per_update,
                    )
                    if not chunk_rows:
                        break

                    updates_completed_now = len(chunk_rows)
                    completed_updates += updates_completed_now
                    sample_count += (
                        updates_completed_now
                        * learner.episode_steps_per_update
                        * config.episodes_per_batch
                    )
                    chunk_count += 1
                    chunk_mean = jnp.mean(
                        jnp.stack(chunk_rows, axis=0), axis=0
                    )  # float32 (M,)
                    checkpoint_due = (
                        chunk_count % config.checkpoint_every_chunks == 0
                        or completed_updates == learner.num_updates
                        or interrupted
                    )
                    validation_due = config.validation_prop > 0.0 and (
                        chunk_count % config.validation_every_chunks == 0
                        or completed_updates == learner.num_updates
                        or interrupted
                    )
                    if checkpoint_due or validation_due:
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
                        episode_ids=_unique_ids(chunk_episode_ids),
                        metrics=_metric_dict(learner.metric_names, last_metrics),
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
                tracking.log_chunk(
                    completed_updates,
                    _metric_dict(learner.metric_names, last_metrics),
                )
                if validation_due:
                    failure_stage = "validation"
                    assert host_state is not None
                    validation_start = time.perf_counter()
                    try:
                        validation_result = _evaluate_validation(
                            runtime,
                            learner.make_policy(host_state),
                            config.evaluation_seed,
                        )
                    finally:
                        validation_seconds_including_compile_segment += (
                            time.perf_counter() - validation_start
                        )
                    validation_metrics = aggregate_metrics(validation_result.aggregate)
                    if config.selection_metric not in validation_metrics:
                        available = ", ".join(sorted(validation_metrics))
                        raise ValueError(
                            "Validation selection metric "
                            f"{config.selection_metric!r} is unavailable; "
                            f"available metrics: {available}."
                        )
                    score = validation_metrics[config.selection_metric]
                    improved = best_validation is None or _is_improved(
                        score,
                        best_validation[0],
                        config.selection_direction,
                    )
                    if improved:
                        validation_policy = learner.export_policy(
                            host_state, runtime.metadata
                        )
                        save_policy_artifact(
                            bundle.path
                            / "policies"
                            / f"validation_{completed_updates:08d}.msgpack",
                            validation_policy,
                            environment_metadata=(
                                environment_metadata_document(runtime.metadata)
                            ),
                        )
                    append_metric(
                        bundle.path / "metrics.jsonl",
                        MetricRecord(
                            kind="evaluation",
                            split="validation",
                            step=completed_updates,
                            sample_count=(validation_result.aggregate.step_count),
                            seed=config.evaluation_seed,
                            episode_ids=tuple(
                                episode.source_block_id
                                for episode in (validation_result.per_seed[0].episodes)
                            ),
                            metrics=validation_metrics,
                            wall_time_seconds=(validation_result.wall_time_seconds),
                        ),
                    )
                    tracking.log_evaluation(
                        completed_updates,
                        "validation",
                        validation_metrics,
                        seed=config.evaluation_seed,
                    )
                    if improved:
                        best_validation = (score, completed_updates)
                        _write_validation_selection(
                            bundle,
                            best_validation,
                            config.selection_metric,
                            config.selection_direction,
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
                tracking.finish()
            raise
        finally:
            iterator.close()

        failure_stage = "final_policy_export"
        try:
            # Export only inference parameters; optimizer and RNG state remain
            # in the resumable checkpoint.
            host_state = jax.device_get(learner_state)
            policy_artifact = learner.export_policy(host_state, runtime.metadata)
            failure_stage = "final_policy_publication"
            save_policy_artifact(
                bundle.path / "policies" / "final.msgpack",
                policy_artifact,
                environment_metadata=environment_metadata_document(runtime.metadata),
            )
            failure_stage = "final_policy_tracking"
            tracking.log_artifact_metadata(
                "final_policy",
                {
                    "path": "policies/final.msgpack",
                    "format": "sageflex-policy-v1",
                    "completed_updates": completed_updates,
                },
            )
            if best_validation is None:
                failure_stage = "selection_publication"
                write_json_document(
                    bundle.path / "selection.json",
                    {
                        "schema_version": "1.0.0",
                        "rule": "final_training_checkpoint",
                        "split": "train",
                        "metric": None,
                        "score": None,
                        "step": completed_updates,
                        "policy": "policies/final.msgpack",
                    },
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
                "profile_cache_hit": runtime.scenarios.profile_cache_hit,
                "data_storage": runtime.scenarios.data_storage,
                "host_compact_bytes": runtime.scenarios.compact_bytes,
                "episode_batch_bytes": runtime.scenarios.episode_batch_bytes,
                "resumed": resume_from is not None,
                "selection": (
                    {
                        "split": "validation",
                        "metric": config.selection_metric,
                        "direction": config.selection_direction,
                        "score": best_validation[0],
                        "step": best_validation[1],
                    }
                    if best_validation is not None
                    else {
                        "split": "train",
                        "metric": None,
                        "score": None,
                        "step": completed_updates,
                    }
                ),
            }
            if resume_from is not None:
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
            tracking.finish()
        print(
            f"Training {'interrupted' if interrupted else 'completed'}: "
            f"{completed_updates}/{learner.num_updates} updates in "
            f"{segment_seconds:.2f}s"
        )
        print(f"Run bundle: {bundle.path}")
        return TrainResult(
            run_dir=bundle.path,
            completed_updates=completed_updates,
            metric_summary=_metric_dict(learner.metric_names, last_metrics),
            interrupted=interrupted,
        )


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


def _warmup(
    learner: Learner,
    learner_state: Any,
    iterator: ScenarioIterator,
    runtime: ExperimentRuntime,
) -> tuple[float, np.ndarray, tuple[int, ...], ScenarioIterator]:
    """Compile one update, then restore the unconsumed scenario schedule."""
    snapshot = iterator.snapshot()
    batch = next(iterator)
    started = time.perf_counter()
    warm_state, warm_metrics = learner.learn_chunk(learner_state, batch.profiles)
    _, host_metrics = jax.device_get((warm_state, warm_metrics.values))
    compile_seconds = time.perf_counter() - started
    iterator.close()
    restored = runtime.scenarios.restore_batches(snapshot)
    episode_ids = _unique_ids(tuple(item.source_block_id for item in batch.metadata))
    return (
        compile_seconds,
        np.asarray(host_metrics, dtype=np.float32),
        episode_ids,
        restored,
    )


def _learn_updates(
    learner: Learner,
    learner_state: Any,
    iterator: ScenarioIterator,
    runtime: ExperimentRuntime,
    count: int,
    completed_before_chunk: int,
    *,
    debug_per_update: bool,
) -> tuple[Any, ScenarioIterator, list[jax.Array], tuple[int, ...], bool]:
    """Run one transactional chunk while retaining only small metric vectors."""
    chunk_state = learner_state
    chunk_snapshot = iterator.snapshot()
    metric_rows: list[jax.Array] = []
    episode_ids: list[int] = []
    interrupted = False
    for offset in range(count):
        try:
            batch = next(iterator)
            next_state, metrics = learner.learn_chunk(learner_state, batch.profiles)
        except KeyboardInterrupt:
            iterator.close()
            iterator = runtime.scenarios.restore_batches(chunk_snapshot)
            return chunk_state, iterator, [], (), True
        learner_state = next_state
        metric_rows.append(metrics.values)  # float32 (M,)
        episode_ids.extend(item.source_block_id for item in batch.metadata)
        if debug_per_update:
            host_metrics = np.asarray(jax.device_get(metrics.values), dtype=np.float32)
            _print_metrics(
                "Debug update",
                completed_before_chunk + offset + 1,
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
    candidate = config_path or getattr(config, "source_path", None)
    if candidate is None:
        raise ValueError(
            "Training requires a config loaded from a Python file, or an "
            "explicit config_path, so the run can be evaluated later."
        )
    source = Path(candidate).resolve()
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
    evaluation_seed: int,
) -> Any:
    """Evaluate one policy without disturbing the training iterator."""

    def scenarios():
        iterator = runtime.scenarios.batches(
            split="validation",
            batch_size=1,
            seed=evaluation_seed,
            shuffle=False,
            repeat=False,
        )
        try:
            yield from iterator
        finally:
            iterator.close()

    return evaluate_policy(
        runtime.env,
        policy,
        scenarios,
        evaluation_seeds=(evaluation_seed,),
        mode="independent",
        deterministic=True,
    )


def _best_validation(
    records: tuple[MetricRecord, ...],
    metric: str,
    direction: str,
) -> tuple[float, int] | None:
    candidates = [
        (record.metrics[metric], record.step)
        for record in records
        if record.kind == "evaluation"
        and record.split == "validation"
        and metric in record.metrics
    ]
    if not candidates:
        return None
    if direction == "minimize":
        return min(candidates, key=lambda item: (item[0], item[1]))
    if direction == "maximize":
        return min(candidates, key=lambda item: (-item[0], item[1]))
    raise ValueError("selection direction must be 'minimize' or 'maximize'.")


def _is_improved(value: float, best: float, direction: str) -> bool:
    if direction == "minimize":
        return value < best
    if direction == "maximize":
        return value > best
    raise ValueError("selection direction must be 'minimize' or 'maximize'.")


def _write_validation_selection(
    bundle: RunBundle,
    selection: tuple[float, int],
    metric: str,
    direction: str,
) -> None:
    score, step = selection
    policy = f"policies/validation_{step:08d}.msgpack"
    if not (bundle.path / policy).is_file():
        raise FileNotFoundError(
            f"Validation-selected policy is unavailable: {bundle.path / policy}"
        )
    write_json_document(
        bundle.path / "selection.json",
        {
            "schema_version": "1.0.0",
            "rule": f"{direction}_validation_metric",
            "split": "validation",
            "metric": metric,
            "direction": direction,
            "score": score,
            "step": step,
            "policy": policy,
        },
    )


def _build_run_documents(runtime: ExperimentRuntime) -> _RunDocuments:
    repository = Path(__file__).resolve().parents[3]
    source, source_patch, local_sources = capture_source_provenance(
        repository,
        runtime_callables(runtime),
        config_path=runtime.resolved.config_path,
    )
    runtime_document = capture_runtime_provenance()
    runtime_document["lockfile"] = lockfile_record(repository)
    return _RunDocuments(
        environment=environment_document(
            runtime.metadata,
            runtime.env,
            runtime.resolved.algorithm.capabilities,
        ),
        shapes=shape_document(
            runtime.metadata,
            runtime.env,
            runtime.scenarios,
            runtime.resolved.config.episodes_per_batch,
        ),
        config=resolved_config_document(runtime.resolved.config),
        dataset=dataset_provenance(runtime.scenarios),
        normalization=normalization_provenance(runtime.scenarios),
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
    iterator: ScenarioIterator,
    initial_metrics: np.ndarray,
    initial_episode_ids: tuple[int, ...],
) -> RunBundle:
    """Atomically publish a bundle that is resumable from update zero."""
    config = runtime.resolved.config
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    label = config.run_name or f"{config.algorithm}_{config.env_name}"
    path = (
        Path(config.run_root) / f"{timestamp}_{label}"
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
            algorithm=runtime.resolved.algorithm.name,
            environment=documents.environment,
            shapes=documents.shapes,
            normalization=documents.normalization,
            resolved_config=documents.config,
            dataset=documents.dataset,
            source=documents.source,
            seeds=SeedRecord(
                training=config.seed,
                data_split=config.split_seed,
                evaluation_action=config.evaluation_seed,
                evaluation_environment=config.evaluation_seed,
                independent_run=config.seed,
            ),
            runtime=documents.runtime,
            details={
                "status": "running",
                "compile_seconds": compile_seconds,
                "profile_cache_hit": runtime.scenarios.profile_cache_hit,
                "data_storage": runtime.scenarios.data_storage,
                "source_config_path": source_config_path,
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
                metrics=_metric_dict(learner.metric_names, initial_metrics),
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
    iterator: ScenarioIterator | None,
    normalization: NormalizationProvenance,
    completed_updates: int,
    sample_count: int,
    chunk_count: int,
    config: Any,
) -> None:
    if iterator is None:
        raise RuntimeError("Checkpoint publication requires a scenario iterator.")
    envelope = CheckpointEnvelope(
        identity=bundle.identity,
        learner_bytes=learner.serialize_state(host_state),
        runner=RunnerCounters(
            update_count=completed_updates,
            sample_count=sample_count,
            chunk_count=chunk_count,
            schedules={
                "learning_rate": config.learning_rate,
                "chunk_updates": config.chunk_updates,
                "checkpoint_every_chunks": config.checkpoint_every_chunks,
            },
        ),
        scenario=ScenarioState.from_snapshot(iterator.snapshot()),
        normalization=normalization,
    )
    save_checkpoint(
        bundle.path / "checkpoints" / f"resume_{completed_updates:08d}.msgpack",
        envelope,
    )


def _latest_checkpoint(run_dir: Path) -> Path:
    checkpoints = tuple((run_dir / "checkpoints").glob("resume_*.msgpack"))
    if not checkpoints:
        raise FileNotFoundError(f"No resumable checkpoint found in {run_dir}.")
    numbered = tuple((path.stem.removeprefix("resume_"), path) for path in checkpoints)
    if any(
        not step.isdigit() or step != f"{int(step):08d}"
        for step, _ in numbered
    ):
        raise ValueError(f"Run {run_dir} contains an invalid checkpoint filename.")
    return max(numbered, key=lambda item: int(item[0]))[1]


def _metric_dict(names: tuple[str, ...], values: np.ndarray) -> dict[str, float]:
    if values.shape != (len(names),):
        raise ValueError(
            f"Metric vector has shape {values.shape}, expected {(len(names),)}."
        )
    return {name: float(values[index]) for index, name in enumerate(names)}


def _unique_ids(values: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(dict.fromkeys(values))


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
