"""Algorithm-independent chunked training and exact local resume."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, fields, replace
from datetime import datetime, timezone
from functools import partial
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np

from sageflex.algorithms.api import EpisodeBatch, Learner, TrainingMetrics, TrainingResult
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
    save_checkpoint,
    save_policy_artifact,
    truncate_metrics,
    write_json_document,
)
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
from .tracking import ExperimentTracker, create_experiment_tracker
from . import validation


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
class _ResumedTraining:
    """Checkpoint progress and its matching episode and metric history."""

    checkpoint: RestoredCheckpoint
    iterator: EpisodeBatchIterator
    metrics: np.ndarray
    best_validation: validation.ValidationSelection | None


@dataclass(slots=True)
class _TrainingRun:
    """Host-side progress for one seed, independent of its execution batch."""

    runtime: ExperimentRuntime
    documents: _RunDocuments
    bundle: RunBundle
    learner: Learner
    learner_state: Any
    iterator: EpisodeBatchIterator
    completed_updates: int
    sample_count: int
    chunk_count: int
    last_metrics: np.ndarray
    best_validation: validation.ValidationSelection | None
    last_checkpoint_update: int
    created_bundle: bool
    resumed: bool
    compile_seconds: float
    initial_metrics: np.ndarray
    previous_learner_seconds: float
    previous_validation_seconds_including_compile: float
    previous_end_to_end_seconds: float
    tracker: ExperimentTracker | None = None
    interrupted: bool = False
    gradient_warning_shown: bool = False
    all_gradients_rejected_warning_shown: bool = False
    training_start: float | None = None
    learner_seconds_segment: float = 0.0
    validation_seconds_including_compile_segment: float = 0.0
    failure_stage: str = "tracking_setup"
    seed_batch_sizes: tuple[int, ...] = ()
    execution_seed_count: int = 1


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
            {**raw_config, **resume_options},
            config_source_path=str(config_path),
            loaded_source_hashes=config._loaded_source_hashes,
        )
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
        run = _prepare_training_run(runtime, resume_bundle, output_directory)
        return _execute_training_runs((run,), sweep_id=sweep_id)[0]


def run_seed_training(
    configs: Sequence[Any],
    *,
    output_directories: Sequence[str | Path],
    resume_from: Sequence[str | Path | None] | None = None,
    sweep_id: str | None = None,
    data_path: str | Path | None = None,
    saved_split_episode_ids: Mapping[str, Sequence[int]] | None = None,
) -> tuple[TrainingResult, ...]:
    """Train compatible seeds together and retain one ordinary bundle per seed.

    Configurations may differ in training seed and output names, not equations,
    data assignment, or hyperparameters. Learner initialization must use its
    explicit PRNG key rather than a seed captured while building the learner.
    """
    if not configs:
        raise ValueError("Seed training requires at least one configuration.")
    resume_paths = (None,) * len(configs) if resume_from is None else tuple(resume_from)
    requests = tuple(zip(configs, output_directories, resume_paths, strict=True))
    config_paths = tuple(_verified_config_path(config, None) for config in configs)
    comparison_configs = [resolved_config_document(config) for config in configs]
    for document in comparison_configs:
        for name in ("seed", "run_name", "runs_directory"):
            document.pop(name, None)
    if any(document != comparison_configs[0] for document in comparison_configs[1:]):
        raise ValueError("Batched seeds must use the same experiment configuration.")
    if len({Path(path).resolve() for path in output_directories}) != len(configs):
        raise ValueError("Each seed requires a separate output directory.")
    bundles = tuple(RunBundle.open(path) if path is not None else None for path in resume_paths)
    for (_, output, _), bundle in zip(requests, bundles, strict=True):
        if bundle is None:
            continue
        if Path(output).resolve() != bundle.path.resolve():
            raise ValueError("The output directory must match its resumed run directory.")
        metadata = json.loads((bundle.path / "metadata.json").read_text(encoding="utf-8"))
        if metadata["details"].get("status") == "completed":
            raise ValueError(f"Run is already completed; nothing to resume: {bundle.path}")
        if saved_split_episode_ids is None:
            saved_split_episode_ids = json.loads(
                (bundle.path / "dataset.json").read_text(encoding="utf-8")
            )["dataset"]["split_episode_ids"]
    with build_experiment(
        configs[0], purpose="training", config_path=config_paths[0],
        data_path=data_path, saved_split_episode_ids=saved_split_episode_ids,
    ) as runtime:
        runs = []
        for (config, output, _), path, bundle in zip(requests, config_paths, bundles, strict=True):
            seed_runtime = replace(
                runtime,
                resolved=replace(runtime.resolved, config=config, config_path=path),
            )
            runs.append(_prepare_training_run(seed_runtime, bundle, output))
        return _execute_training_runs(runs, sweep_id=sweep_id)


def _prepare_training_run(
    runtime: ExperimentRuntime,
    resume_bundle: RunBundle | None,
    output_directory: str | Path | None,
) -> _TrainingRun:
    """Initialize or restore one seed and create its ordinary run bundle."""
    config = runtime.resolved.config
    # Training runtimes build a learner; evaluation runtimes do not enter here.
    learner = cast(Learner, runtime.learner)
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
    _print_numerical_precision(getattr(runtime.environment, "network", None))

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
    best_validation: validation.ValidationSelection | None = None
    bundle = resume_bundle
    previous_learner_seconds = 0.0
    previous_validation_seconds_including_compile = 0.0
    previous_end_to_end_seconds = 0.0

    if bundle is not None:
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
            learner, learner_state, iterator, runtime,
        )
        print(f"JIT compilation and warm-up: {compile_seconds:.2f}s")
        metric_label = "Initial policy" if completed_updates == 0 else "Resumed policy"
    _print_metrics(
        metric_label,
        completed_updates,
        learner.metric_names,
        initial_metrics,
    )

    created_bundle = bundle is None
    if bundle is None:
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

    run = _TrainingRun(
        runtime=runtime,
        documents=documents,
        bundle=bundle,
        learner=learner,
        learner_state=learner_state,
        iterator=iterator,
        completed_updates=completed_updates,
        sample_count=sample_count,
        chunk_count=chunk_count,
        last_metrics=(
            initial_metrics if saved_training_metrics is None else saved_training_metrics
        ),
        best_validation=best_validation,
        last_checkpoint_update=completed_updates,
        created_bundle=created_bundle,
        resumed=resume_bundle is not None,
        compile_seconds=compile_seconds,
        initial_metrics=initial_metrics,
        previous_learner_seconds=previous_learner_seconds,
        previous_validation_seconds_including_compile=previous_validation_seconds_including_compile,
        previous_end_to_end_seconds=previous_end_to_end_seconds,
    )
    return run


def _start_training_run(
    run: _TrainingRun, sweep_id: str | None, trackers: ExitStack,
    *, multiple_runs: bool = False,
) -> None:
    """Open tracking, recover saved validation, and score the initial policy."""
    runtime, learner = run.runtime, run.learner
    config, bundle, documents = runtime.resolved.config, run.bundle, run.documents
    run.tracker = create_experiment_tracker(
        bundle.path,
        mode=config.tracking_mode,
        local_run_id=None,
        local_sweep_id=sweep_id,
        entity=config.tracking_entity,
        project=config.tracking_project,
        resolved_config=documents.config,
        multiple_runs=multiple_runs,
    )
    trackers.callback(run.tracker.finish)
    run.failure_stage = "initial_tracking_log"
    if run.created_bundle:
        run.tracker.log_chunk(
            0,
            runtime.resolved.algorithm_definition.metrics_to_track.select(
                _named_metrics(learner.metric_names, run.initial_metrics),
            ),
        )
    # Tracking setup is outside the successful training segment.
    run.training_start = time.perf_counter()
    if run.resumed and config.selection_strategy == "validation":
        run.failure_stage = "validation_tracking_recovery"
        resumed_records = validation.validation_records_for_step(
            read_metrics(bundle.path / "metrics.jsonl"),
            run.completed_updates,
            config.constraint_mode,
            config.validation_seeds,
        )
        if resumed_records:
            validation.log_validation_tracking(
                run.tracker,
                bundle.path,
                resumed_records,
                validation.selection_from_records(
                    resumed_records,
                    config.constraint_mode,
                    config.feasibility_tolerance,
                ),
            )
    if config.selection_strategy == "validation":
        metrics_path = bundle.path / "metrics.jsonl"
        validation_records = (
            read_metrics(metrics_path) if metrics_path.exists() else ()
        )
        resumed_boundary = run.resumed and (
            run.chunk_count % config.validation_interval_chunks == 0
            or run.completed_updates == learner.total_updates
        )
        validation_due = (
            run.completed_updates == 0 or resumed_boundary
        ) and not validation.validation_records_for_step(
            validation_records,
            run.completed_updates,
            config.constraint_mode,
            config.validation_seeds,
        )
    else:
        validation_due = False
    if validation_due:
        _validate_training_run(run)



def _execute_training_runs(
    runs: Sequence[_TrainingRun], *, sweep_id: str | None,
) -> tuple[TrainingResult, ...]:
    """Use one host lifecycle for single seeds and vectorized seed groups."""
    active_run: _TrainingRun | None = None
    computing_runs: Sequence[_TrainingRun] = ()
    completed_runs: set[int] = set()
    compiled_updates: dict[tuple[int, bool], Any] = {}
    with ExitStack() as trackers:
        try:
            with ExitStack() as iterators:
                for run in runs:
                    # The iterator can be replaced after an interrupted chunk.
                    iterators.callback(lambda run=run: run.iterator.close())
                for run in runs:
                    active_run = run
                    run.execution_seed_count = len(runs)
                    _start_training_run(run, sweep_id, trackers, multiple_runs=len(runs) > 1)
                while True:
                    groups: dict[int, list[_TrainingRun]] = {}
                    for run in runs:
                        if run.interrupted or run.completed_updates == run.learner.total_updates:
                            continue
                        requested = min(
                            run.runtime.resolved.config.updates_per_chunk,
                            run.learner.total_updates - run.completed_updates,
                        )
                        groups.setdefault(requested, []).append(run)
                    if not groups:
                        break
                    for requested, group in groups.items():
                        active_run = None
                        computing_runs = group
                        publications, seconds_per_seed = _advance_training_group(
                            group, requested, compiled_updates,
                        )
                        computing_runs = ()
                        if any(run.interrupted for run in group):
                            for run in runs:
                                if run.completed_updates < run.learner.total_updates:
                                    run.interrupted = True
                            break
                        for run, episode_ids, completed, host_state, checkpoint_due in publications:
                            active_run = run
                            _publish_training_chunk(
                                run, episode_ids, seconds_per_seed, completed,
                                host_state, checkpoint_due,
                            )
                            config = run.runtime.resolved.config
                            if config.selection_strategy == "validation" and (
                                run.chunk_count % config.validation_interval_chunks == 0
                                or run.completed_updates == run.learner.total_updates
                            ):
                                _validate_training_run(run)
                            _print_metrics(
                                f"Training seed={config.seed}", run.completed_updates,
                                run.learner.metric_names, run.last_metrics,
                            )
                for run in runs:
                    active_run = run
                    if run.last_checkpoint_update != run.completed_updates:
                        run.failure_stage = "checkpoint_publication"
                        _save_resume_checkpoint(
                            run.bundle, run.learner, jax.device_get(run.learner_state),
                            run.iterator, run.documents.normalization,
                            run.completed_updates, run.sample_count, run.chunk_count,
                            run.runtime.resolved.config,
                        )
            results = []
            for run in runs:
                active_run = run
                results.append(_finish_training_run(run))
                completed_runs.add(id(run))
            if len(runs) > 1:
                starts = [run.training_start for run in runs if run.training_start is not None]
                execution = {
                    "id": datetime.now(timezone.utc).isoformat(),
                    "seeds": [run.runtime.resolved.config.seed for run in runs],
                    "run_directories": [str(run.bundle.path) for run in runs],
                    "wall_seconds": time.perf_counter() - min(starts),
                    "compile_seconds": sum(run.compile_seconds for run in runs),
                    "learner_seconds": sum(run.learner_seconds_segment for run in runs),
                    "validation_seconds_including_compile": sum(
                        run.validation_seconds_including_compile_segment for run in runs
                    ),
                }
                for run in runs:
                    run.bundle.update_details({"seed_execution": execution})
            return tuple(results)
        except BaseException as error:
            for run in runs:
                if id(run) in completed_runs:
                    continue
                failed_here = run is active_run or any(run is member for member in computing_runs)
                _record_training_failure(
                    run, error, run.failure_stage if failed_here else "peer_run_failure",
                )
            raise


def _record_training_failure(run: _TrainingRun, error: BaseException, stage: str) -> None:
    """Record the failed run stage and elapsed work."""
    segment_seconds = (
        time.perf_counter() - run.training_start if run.training_start is not None else 0.0
    )
    run.bundle.update_details({
        "status": "failed",
        "last_failure": {"stage": stage, "error_type": type(error).__name__},
        **_cumulative_timing_details(
            previous_learner_seconds=run.previous_learner_seconds,
            previous_validation_seconds=run.previous_validation_seconds_including_compile,
            previous_end_to_end_seconds=run.previous_end_to_end_seconds,
            learner_seconds_segment=run.learner_seconds_segment,
            validation_seconds_segment=run.validation_seconds_including_compile_segment,
            end_to_end_seconds_segment=segment_seconds,
        ),
    })


def _compute_training_group(
    runs: Sequence[_TrainingRun], update_count: int,
    compiled_updates: dict[tuple[int, bool], Any],
) -> tuple[tuple[list[jax.Array], tuple[int, ...]], ...]:
    """Compute one chunk; interruption restores every participating schedule."""
    single_seed = len(runs) == 1
    snapshots = tuple(run.iterator.snapshot() for run in runs)
    shared_profiles = all(
        run.runtime.episode_provider is runs[0].runtime.episode_provider
        and snapshot == snapshots[0]
        for run, snapshot in zip(runs[1:], snapshots[1:], strict=True)
    )
    state = runs[0].learner_state if single_seed else tuple(run.learner_state for run in runs)
    metric_rows: list[list[jax.Array]] = [[] for _ in runs]
    episode_ids: list[list[int]] = [[] for _ in runs]
    signature = (len(runs), shared_profiles)
    update = runs[0].learner.update
    if not single_seed:
        update = compiled_updates.get(signature)
    try:
        for offset in range(update_count):
            if shared_profiles:
                batch = next(runs[0].iterator)
                profiles = batch.profiles
                batches = (batch,) * len(runs)
            else:
                batches = tuple(next(run.iterator) for run in runs)
                profiles = jax.tree.map(
                    lambda *arrays: jnp.stack(arrays), *(batch.profiles for batch in batches),
                )
            if update is None:
                for run in runs:
                    run.failure_stage = "compilation"
                compile_start = time.perf_counter()
                update_seeds = jax.jit(partial(
                    _update_seeds, runs[0].learner.update,
                    shared_profiles=shared_profiles,
                ))
                update = update_seeds.lower(state, profiles).compile()
                compiled_updates[signature] = update
                seconds_per_seed = (time.perf_counter() - compile_start) / len(runs)
                for run in runs:
                    run.compile_seconds += seconds_per_seed
            for run in runs:
                run.failure_stage = "learner"
            state, metrics = update(state, profiles)
            metric_values = cast(jax.Array, metrics.metric_values)
            rows = (metric_values,) if single_seed else metric_values
            for index, (run, batch, row) in enumerate(zip(runs, batches, rows, strict=True)):
                metric_rows[index].append(row)
                episode_ids[index].extend(episode.source_block_id for episode in batch.metadata)
                if run.runtime.resolved.config.log_each_update:
                    _print_metrics(
                        f"Debug seed={run.runtime.resolved.config.seed} update",
                        run.completed_updates + offset + 1, run.learner.metric_names,
                        jax.device_get(row),
                    )
        jax.block_until_ready((state, metric_rows))
        if shared_profiles:
            next_snapshot = runs[0].iterator.snapshot()
            for run in runs[1:]:
                run.iterator.close()
                run.iterator = run.runtime.episode_provider.restore_batches(next_snapshot)
    except KeyboardInterrupt:
        for run, snapshot in zip(runs, snapshots, strict=True):
            run.iterator.close()
            run.iterator = run.runtime.episode_provider.restore_batches(snapshot)
            run.interrupted = True
        return tuple(([], ()) for _ in runs)

    states = (state,) if single_seed else state
    for run, next_state in zip(runs, states, strict=True):
        run.learner_state = next_state
    return tuple(
        (rows, tuple(ids)) for rows, ids in zip(metric_rows, episode_ids, strict=True)
    )


def _advance_training_group(
    runs: Sequence[_TrainingRun], update_count: int,
    compiled_updates: dict[tuple[int, bool], Any],
) -> tuple[list[tuple[_TrainingRun, tuple[int, ...], int, Any, bool]], float]:
    """Commit each seed's metrics and counters after one shared computation."""
    for run in runs:
        run.failure_stage = "learner"
        if len(runs) not in run.seed_batch_sizes:
            run.seed_batch_sizes += (len(runs),)
    previous_compile_seconds = sum(run.compile_seconds for run in runs)
    started = time.perf_counter()
    publications = []
    try:
        chunks = _compute_training_group(runs, update_count, compiled_updates)
        for run, (rows, episode_ids) in zip(runs, chunks, strict=True):
            if not rows:
                continue
            config = run.runtime.resolved.config
            completed = len(rows)
            run.completed_updates += completed
            run.sample_count += (
                completed * run.learner.steps_per_environment_per_update * config.num_parallel_envs
            )
            run.chunk_count += 1
            mean_metrics = jnp.mean(jnp.stack(rows), axis=0)
            checkpoint_due = (
                run.chunk_count % config.checkpoint_interval_chunks == 0
                or run.completed_updates == run.learner.total_updates
                or run.interrupted
            )
            if checkpoint_due:
                host_state, run.last_metrics = jax.device_get((run.learner_state, mean_metrics))
            else:
                host_state, run.last_metrics = None, jax.device_get(mean_metrics)
            run.last_metrics = np.asarray(run.last_metrics, dtype=np.float32)
            publications.append((run, episode_ids, completed, host_state, checkpoint_due))
    finally:
        # Allocate shared device/host work once, not once per seed in sweep totals.
        compile_seconds = sum(run.compile_seconds for run in runs) - previous_compile_seconds
        seconds_per_seed = max(0.0, time.perf_counter() - started - compile_seconds) / len(runs)
        for run in runs:
            run.learner_seconds_segment += seconds_per_seed
    return publications, seconds_per_seed


def _finish_training_run(run: _TrainingRun) -> TrainingResult:
    """Close out one seed after its data iterator has stopped."""
    learner, bundle = run.learner, run.bundle
    segment_seconds = _finalize_training(run)
    print(
        f"Training {'interrupted' if run.interrupted else 'completed'}: "
        f"{run.completed_updates}/{learner.total_updates} updates in "
        f"{segment_seconds:.2f}s"
    )
    if run.all_gradients_rejected_warning_shown:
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
        completed_updates=run.completed_updates,
        metric_summary=_named_metrics(learner.metric_names, run.last_metrics),
        interrupted=run.interrupted,
    )


def _validate_training_run(run: _TrainingRun) -> None:
    """Evaluate and publish one seed without changing its training schedule."""
    runtime, learner = run.runtime, run.learner
    config, bundle = runtime.resolved.config, run.bundle
    assert run.tracker is not None
    run.failure_stage = "validation"
    validation_start = time.perf_counter()
    try:
        validation_result = validation.evaluate_validation(
            runtime,
            learner.build_policy(run.learner_state),
            config.validation_seeds,
        )
    finally:
        run.validation_seconds_including_compile_segment += (
            time.perf_counter() - validation_start
        )
    run.best_validation = validation.publish_validation(
        runtime,
        learner,
        run.learner_state,
        bundle,
        run.tracker,
        validation_result,
        run.completed_updates,
        run.best_validation,
    )


def _publish_training_chunk(
    run: _TrainingRun,
    chunk_episode_ids: tuple[int, ...],
    chunk_learner_seconds: float,
    updates_completed_now: int,
    host_state: Any,
    checkpoint_due: bool,
) -> None:
    """Publish one seed after its learner and episode cursor commit together."""
    runtime, learner = run.runtime, run.learner
    config, bundle = runtime.resolved.config, run.bundle
    documents = run.documents
    assert run.tracker is not None
    run.failure_stage = "training_metric_publication"
    training_metric_summary = _named_metrics(learner.metric_names, run.last_metrics)
    append_metric(
        bundle.path / "metrics.jsonl",
        MetricRecord(
            kind="train",
            split="train",
            step=run.completed_updates,
            sample_count=run.sample_count,
            seed=config.seed,
            episode_ids=_unique_episode_ids(chunk_episode_ids),
            metrics=training_metric_summary,
            wall_time_seconds=chunk_learner_seconds,
        ),
    )
    if checkpoint_due:
        run.failure_stage = "checkpoint_publication"
        _save_resume_checkpoint(
            bundle,
            learner,
            host_state,
            run.iterator,
            documents.normalization,
            run.completed_updates,
            run.sample_count,
            run.chunk_count,
            config,
        )
        run.last_checkpoint_update = run.completed_updates
    run.failure_stage = "training_tracking"
    (
        run.gradient_warning_shown,
        run.all_gradients_rejected_warning_shown,
    ) = _warn_about_rejected_environment_gradients(
        training_metric_summary,
        run.completed_updates,
        updates_completed_now,
        run.gradient_warning_shown,
        run.all_gradients_rejected_warning_shown,
    )
    run.tracker.log_chunk(
        run.completed_updates,
        runtime.resolved.algorithm_definition.metrics_to_track.select(
            training_metric_summary,
        ),
    )


def _finalize_training(run: _TrainingRun) -> float:
    """Publish the final policy, selection and run metadata."""
    runtime, learner, bundle = run.runtime, run.learner, run.bundle
    assert run.tracker is not None and run.training_start is not None
    config = runtime.resolved.config
    run.failure_stage = "final_policy_export"
    # Export only inference parameters; optimizer and RNG state remain
    # in the resumable checkpoint.
    policy_artifact = learner.export_policy(
        run.learner_state, runtime.environment_metadata,
    )
    run.failure_stage = "final_policy_publication"
    save_policy_artifact(
        bundle.path / "policies" / "final.msgpack",
        policy_artifact,
        environment_metadata=environment_metadata_document(runtime.environment_metadata),
    )
    run.failure_stage = "final_policy_tracking"
    run.tracker.log_artifact_metadata(
        "final_policy",
        {
            "path": "policies/final.msgpack",
            "format": "sageflex-policy-v1",
            "completed_updates": run.completed_updates,
        },
    )
    if config.selection_strategy == "final":
        run.failure_stage = "selection_publication"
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
                "step": run.completed_updates,
                "policy": "policies/final.msgpack",
            },
        )
    elif run.best_validation is None:
        raise RuntimeError(
            "Validation selection completed without a selected policy."
        )

    run.failure_stage = "final_metadata"
    segment_seconds = time.perf_counter() - run.training_start
    timing_details = _cumulative_timing_details(
        previous_learner_seconds=run.previous_learner_seconds,
        previous_validation_seconds=(
            run.previous_validation_seconds_including_compile
        ),
        previous_end_to_end_seconds=run.previous_end_to_end_seconds,
        learner_seconds_segment=run.learner_seconds_segment,
        validation_seconds_segment=(
            run.validation_seconds_including_compile_segment
        ),
        end_to_end_seconds_segment=segment_seconds,
    )
    learner_seconds = timing_details["learner_seconds"]
    final_details = {
        "status": "interrupted" if run.interrupted else "completed",
        **timing_details,
        "completed_updates": run.completed_updates,
        "sample_count": run.sample_count,
        "environment_steps_per_second": (
            run.sample_count / learner_seconds if learner_seconds else 0.0
        ),
        "profile_cache_hit": runtime.episode_provider.profile_cache_hit,
        "data_storage": runtime.episode_provider.data_storage,
        "host_compact_bytes": runtime.episode_provider.compact_bytes,
        "episode_batch_bytes": runtime.episode_provider.episode_batch_bytes,
        "resumed": run.resumed,
        "seed_batch_sizes": list(run.seed_batch_sizes),
        "learner_time_allocation": "equal_share_of_seed_batch",
        "end_to_end_time_scope": (
            "shared_seed_execution" if run.execution_seed_count > 1
            else "single_run"
        ),
        "selection": (
            validation.validation_selection_document(
                run.best_validation,
                config.validation_seeds,
                policy=None,
            )
            if run.best_validation is not None
            else {
                "split": "train",
                "strategy": "final",
                "constraint_mode": config.constraint_mode,
                "metric": None,
                "score": None,
                "step": run.completed_updates,
            }
        ),
    }
    if run.resumed:
        final_details["last_resume_compile_seconds"] = run.compile_seconds
        final_details["last_resume_learner_seconds"] = run.learner_seconds_segment
        final_details["last_resume_validation_seconds_including_compile"] = (
            run.validation_seconds_including_compile_segment
        )
        final_details["last_resume_end_to_end_seconds"] = segment_seconds
    else:
        final_details["compile_seconds"] = run.compile_seconds
    bundle.update_details(final_details)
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
    best_validation = validation.select_best_validation(
        saved_records,
        config.constraint_mode,
        config.feasibility_tolerance,
        config.validation_seeds,
    )
    if best_validation is not None:
        validation.write_validation_selection(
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


def _update_seeds(
    update: Callable[[Any, EpisodeBatch], tuple[Any, TrainingMetrics]],
    learner_states: tuple[Any, ...],
    profiles: EpisodeBatch,
    *,
    shared_profiles: bool = True,
) -> tuple[Any, TrainingMetrics]:
    """Advance each independent seed once; metric values have shape (S, M).

    Stack and split the independent states inside JIT to avoid per-leaf host
    dispatch. Shared profiles have no seed axis; otherwise each seed has its
    own (B, P_group, T) profile leaves.
    """
    stacked_states = jax.tree.map(lambda *arrays: jnp.stack(arrays), *learner_states)
    next_states, metrics = jax.vmap(
        update,
        in_axes=(0, None if shared_profiles else 0),
    )(stacked_states, profiles)
    return tuple(
        jax.tree.map(lambda array: array[index], next_states)
        for index in range(len(learner_states))
    ), metrics


def _compile_first_update(
    learner: Learner,
    learner_state: Any,
    iterator: EpisodeBatchIterator,
    runtime: ExperimentRuntime,
) -> tuple[float, np.ndarray, tuple[int, ...], EpisodeBatchIterator]:
    """Warm up one update, then restore the unconsumed episode schedule."""
    snapshot = iterator.snapshot()
    episode_batch = next(iterator)
    started = time.perf_counter()
    updated_state, training_metrics = learner.update(learner_state, episode_batch.profiles)
    # Include the full update in compilation timing without copying its
    # optimizer or replay buffers to the host just to discard them.
    jax.block_until_ready((updated_state, training_metrics))
    host_metrics = jax.device_get(training_metrics.metric_values)
    compile_seconds = time.perf_counter() - started
    iterator.close()
    restored = runtime.episode_provider.restore_batches(snapshot)
    return (
        compile_seconds,
        np.asarray(host_metrics, dtype=np.float32),
        _unique_episode_ids(tuple(episode.source_block_id for episode in episode_batch.metadata)),
        restored,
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
    if (
        runtime.resolved.config_path is not None
        and runtime.resolved.config_path.is_relative_to(repository)
    ):
        source_config_path = runtime.resolved.config_path.relative_to(
            repository
        ).as_posix()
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
    iterator: EpisodeBatchIterator,
    normalization: NormalizationProvenance,
    completed_updates: int,
    sample_count: int,
    chunk_count: int,
    config: Any,
) -> None:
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
