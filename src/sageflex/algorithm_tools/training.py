"""Build runs and publish training records, checkpoints and validation."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any, cast

import jax
import jax.numpy as jnp
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec
import numpy as np

from sageflex.algorithms.api import (
    EpisodeBatch,
    Learner,
    TrainingMetrics,
    TrainingResult,
)
from sageflex.data.providers import EpisodeBatchIterator
from sageflex.project import project_root
from sageflex.algorithm_tools.configuration import config_source, load_config, snapshot_config

from sageflex.algorithm_tools.artifacts import (
    CheckpointRecord,
    DatasetProvenance,
    MetricRecord,
    NormalizationProvenance,
    RunBundle,
    RestoredCheckpoint,
    RunnerCounters,
    SeedRecord,
    SourceProvenance,
    append_metric,
    build_run_identity,
    environment_metadata_document,
    file_sha256,
    _OPERATIONAL_CONFIG_FIELDS,
    load_checkpoint,
    prune_resume_checkpoints,
    read_metrics,
    save_checkpoint,
    save_policy_artifact,
    truncate_metrics,
    write_json_document,
)
from sageflex.algorithm_tools.provenance import (
    capture_source_provenance,
    capture_runtime_provenance,
    dataset_provenance,
    environment_document,
    lockfile_record,
    normalization_provenance,
    project_source_hashes,
    resolved_config_document,
    collect_runtime_callables,
    shape_document,
    to_json_value,
)
from sageflex.api import ExperimentRuntime, build_experiment
from sageflex.algorithm_tools.tracking import (
    ExperimentTracker,
    create_experiment_tracker,
)
from sageflex.evaluation import validation
from sageflex.evaluation.policy import format_policy_metrics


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
    runtime: dict[str, Any]


@dataclass(frozen=True, slots=True)
class _ResumedTraining:
    """Checkpoint progress and its matching episode and metric history."""

    checkpoint: RestoredCheckpoint
    iterator: EpisodeBatchIterator
    metrics: np.ndarray
    best_validation: validation.ValidationSelection | None


@dataclass(slots=True)
class TrainingRun:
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
    selected_validation: validation.ValidationSelection | None
    last_checkpoint_update: int
    created_bundle: bool
    resumed: bool
    compile_seconds: float
    initial_metrics: np.ndarray
    previous_learner_seconds: float
    previous_validation_seconds_including_compile: float
    previous_end_to_end_seconds: float
    tracker: ExperimentTracker | None = None
    gradient_warning_shown: bool = False
    all_gradients_rejected_warning_shown: bool = False
    adjoint_warning_shown: bool = False
    training_start: float | None = None
    learner_seconds_segment: float = 0.0
    validation_seconds_including_compile_segment: float = 0.0
    seed_batch_sizes: tuple[int, ...] = ()
    execution_seed_count: int = 1


def run_training(
    config: Any = None,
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
    resume_bundle = _open_resume_bundle(resume_from)
    if resume_bundle is None:
        config_path = _verified_config_path(config, config_path)
    else:
        config = load_config(
            resume_bundle.path / "config.py", recorded_files=resume_bundle.project_files
        )
        config_path = config.config_source_path
        dataset = json.loads(
            (resume_bundle.path / "dataset.json").read_text(encoding="utf-8")
        )["dataset"]
        if data_path is None:
            data_path = dataset["local_path"]
        if saved_split_episode_ids is None:
            saved_split_episode_ids = dataset["split_episode_ids"]
    if resume_options:
        if resume_from is None:
            raise ValueError("resume_options requires resume_from (CLI: --resume).")
        unsupported = set(resume_options) - _OPERATIONAL_CONFIG_FIELDS
        if unsupported:
            raise ValueError(
                f"Unsupported resume options: {sorted(unsupported)}. "
                f"Allowed operational fields: {sorted(_OPERATIONAL_CONFIG_FIELDS)}."
            )
        for name, value in resume_options.items():
            setattr(config, name, value)
    if resume_from is not None and output_directory is not None:
        if Path(resume_from).resolve() != Path(output_directory).resolve():
            raise ValueError(
                "output_directory must match resume_from when both are supplied."
            )
    with build_experiment(
        config,
        purpose="training",
        config_path=config_path,
        data_path=data_path,
        saved_split_episode_ids=saved_split_episode_ids,
    ) as runtime:
        run = _prepare_training_run(runtime, resume_bundle, output_directory)
        return runtime.algorithm_definition.learn((run,), sweep_id=sweep_id)[0]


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
    bundles = tuple(_open_resume_bundle(path) for path in resume_paths)
    configs = tuple(
        load_config(bundle.path / "config.py", recorded_files=bundle.project_files)
        if bundle is not None else snapshot_config(config)
        for config, bundle in zip(configs, bundles, strict=True)
    )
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
    for (_, output, _), bundle in zip(requests, bundles, strict=True):
        if bundle is None:
            continue
        if Path(output).resolve() != bundle.path.resolve():
            raise ValueError(
                "The output directory must match its resumed run directory."
            )
        dataset = json.loads((bundle.path / "dataset.json").read_text(encoding="utf-8"))["dataset"]
        if data_path is None:
            data_path = dataset["local_path"]
        if saved_split_episode_ids is None:
            saved_split_episode_ids = dataset["split_episode_ids"]
    with build_experiment(
        configs[0],
        purpose="training",
        config_path=config_paths[0],
        data_path=data_path,
        saved_split_episode_ids=saved_split_episode_ids,
    ) as runtime:
        runs = []
        for (config, output, _), path, bundle in zip(
            requests, config_paths, bundles, strict=True
        ):
            seed_runtime = replace(
                runtime,
                config=config,
                config_path=path,
            )
            runs.append(_prepare_training_run(seed_runtime, bundle, output))
        return runtime.algorithm_definition.learn(runs, sweep_id=sweep_id)


def _open_resume_bundle(path: str | Path | None) -> RunBundle | None:
    """Open an unfinished run for either ordinary or seed-batched resume."""
    if path is None:
        return None
    if Path(path).is_file():
        raise ValueError(
            "resume_from must be the run directory, not a checkpoint or "
            "policy file. Use 'sageflex train --resume runs/RUN'."
        )
    bundle = RunBundle.open(path)
    metadata = json.loads((bundle.path / "metadata.json").read_text(encoding="utf-8"))
    if metadata["details"].get("status") == "completed":
        raise ValueError(f"Run is already completed; nothing to resume: {bundle.path}")
    return bundle


def _prepare_training_run(
    runtime: ExperimentRuntime,
    resume_bundle: RunBundle | None,
    output_directory: str | Path | None,
) -> TrainingRun:
    """Initialize or restore one seed and create its ordinary run bundle."""
    config = runtime.config
    if config.selection_strategy == "validation" and (
        config.validation_fraction <= 0 or not config.validation_seeds
    ):
        raise ValueError(
            "Validation selection requires a positive validation_fraction and validation_seeds."
        )
    # Training runtimes build a learner; evaluation runtimes do not enter here.
    learner = cast(Learner, runtime.learner)
    episode_batch_size = learner.episode_batch_size or config.num_parallel_envs
    episode_batch_bytes = (
        runtime.episode_provider.episode_batch_bytes
        * episode_batch_size // config.num_parallel_envs
    )
    print(runtime.episode_provider.assignment_summary)
    print("Full data assignments: run metadata.json -> details.data_assignments")
    print(
        f"Episode data: {type(runtime.episode_provider).__name__} | "
        f"cache={'hit' if runtime.episode_provider.profile_cache_hit else 'built'} | "
        f"storage={runtime.episode_provider.data_storage} | "
        f"host={runtime.episode_provider.compact_bytes / (1024**2):.2f} MiB | "
        "batch="
        f"{episode_batch_bytes / (1024**2):.2f} MiB"
    )
    _print_numerical_precision(getattr(runtime.environment, "network", None))

    learner_state = learner.initialize(jax.random.PRNGKey(config.seed))
    initial_state_shardings = jax.tree.map(
        lambda array: jax.device_put(array).sharding, learner_state
    )
    iterator = runtime.episode_provider.batches(
        split="train",
        batch_size=episode_batch_size,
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
        documents = _build_run_documents(runtime)
        previous_metadata = json.loads(
            (bundle.path / "metadata.json").read_text(encoding="utf-8")
        )
        previous_details = previous_metadata["details"]
        previous_learner_seconds = float(previous_details.get("learner_seconds", 0.0))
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
        # Commit fresh or restored state before warmup so subsequent updates
        # reuse its device-placement specialization without changing values.
        state_sharding = initial_state_shardings
        if config.training_device_ids is not None:
            devices = [jax.local_devices()[index] for index in config.training_device_ids]
            mesh = Mesh(
                np.asarray(devices), ("environments",), axis_types=(AxisType.Auto,)
            )
            state_sharding = NamedSharding(mesh, PartitionSpec())
        learner_state = jax.device_put(learner_state, state_sharding)
        (
            compile_seconds,
            initial_metrics,
            initial_episode_ids,
            iterator,
        ) = _compile_first_update(
            learner,
            learner_state,
            iterator,
            runtime,
        )
        print(f"JIT compilation and warm-up: {compile_seconds:.2f}s")
        metric_label = "Initial policy" if completed_updates == 0 else "Resumed policy"
    print_metrics(
        metric_label,
        completed_updates,
        learner.metric_names,
        initial_metrics,
    )

    if resume_bundle is None:
        # Compiling the first update also loads modules imported inside custom steps.
        documents = _build_run_documents(runtime)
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

    run = TrainingRun(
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
            initial_metrics
            if saved_training_metrics is None
            else saved_training_metrics
        ),
        selected_validation=best_validation,
        last_checkpoint_update=completed_updates,
        created_bundle=resume_bundle is None,
        resumed=resume_bundle is not None,
        compile_seconds=compile_seconds,
        initial_metrics=initial_metrics,
        previous_learner_seconds=previous_learner_seconds,
        previous_validation_seconds_including_compile=previous_validation_seconds_including_compile,
        previous_end_to_end_seconds=previous_end_to_end_seconds,
    )
    return run


def _validation_due(run: TrainingRun) -> bool:
    config = run.runtime.config
    return (
        config.validation_fraction > 0
        and bool(config.validation_seeds)
        and (
            run.completed_updates == 0
            or run.completed_updates == run.learner.total_updates
            or run.chunk_count % config.validation_interval_chunks == 0
        )
    )


def start_training_run(
    run: TrainingRun,
    sweep_id: str | None,
    trackers: ExitStack,
    *,
    multiple_runs: bool = False,
) -> None:
    """Open tracking and score the initial policy or an unscored resume boundary."""
    runtime, learner = run.runtime, run.learner
    config, bundle, documents = runtime.config, run.bundle, run.documents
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
    if run.created_bundle:
        run.tracker.log_chunk(
            0,
            runtime.algorithm_definition.metrics_to_track.select(
                _named_metrics(learner.metric_names, run.initial_metrics),
            ),
        )
    # Tracking setup is outside the successful training segment.
    run.training_start = time.perf_counter()
    if not _validation_due(run):
        return
    if run.resumed:
        records = validation.validation_records_for_step(
            read_metrics(bundle.path / "metrics.jsonl"),
            run.completed_updates,
            config.selection_criterion,
            config.validation_seeds,
        )
        if records:
            if config.selection_strategy == "final":
                run.selected_validation = validation.selection_from_records(
                    records, config.selection_criterion, config.feasibility_tolerance
                )
            return
    _validate_training_run(run)


def _finish_training_run(run: TrainingRun) -> TrainingResult:
    """Close out one seed after its data iterator has stopped."""
    learner, bundle = run.learner, run.bundle
    segment_seconds = _finalize_training(run)
    print(
        "Training completed: "
        f"{run.completed_updates}/{learner.total_updates} updates in "
        f"{segment_seconds:.2f}s"
    )
    selected = run.selected_validation
    selected_step = selected.step if selected is not None else run.completed_updates
    print(f"Selected policy: update {selected_step} ({run.runtime.config.selection_strategy})")
    if selected is not None:
        print(
            f"Validation | seeds={len(run.runtime.config.validation_seeds)} | "
            f"episodes={selected.episode_count} | criterion={selected.selection_criterion}"
        )
        print(format_policy_metrics(selected))
        if selected.selection_criterion == "constraint":
            print(
                "Worst-seed mean normalized constraint violation: "
                f"{selected.normalized_constraint_violation_worst_seed:.6g}"
            )
        if selected.feasible is not None:
            print(f"Feasible: {selected.feasible}")
    if run.all_gradients_rejected_warning_shown:
        print(
            "WARNING: This run segment includes updates with no usable "
            "environment gradients. Completion does not imply successful "
            "learning; review rejected_environment_gradient_fraction in metrics.jsonl.",
            file=sys.stderr,
            flush=True,
        )
    print(f"Run bundle: {bundle.path}")
    return TrainingResult(
        run_directory=bundle.path,
        completed_updates=run.completed_updates,
        metric_summary=_named_metrics(learner.metric_names, run.last_metrics),
        interrupted=False,
        selected_step=selected_step,
        aggregate=selected,
        wall_time_seconds=segment_seconds,
    )


def _validate_training_run(run: TrainingRun) -> None:
    """Evaluate and publish one seed without changing its training schedule."""
    runtime, learner = run.runtime, run.learner
    config, bundle = runtime.config, run.bundle
    assert run.tracker is not None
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
    # Inference can import project modules that the training update never uses.
    if config._loaded_source_hashes:
        files = project_source_hashes(runtime.config_path, config._loaded_source_hashes)
        if files.keys() - bundle.project_files.keys():
            bundle.project_files.update(files)
            bundle.update_details({"validation_project_files": bundle.project_files})
    run.selected_validation = validation.publish_validation(
        runtime,
        learner,
        run.learner_state,
        bundle,
        run.tracker,
        validation_result,
        run.completed_updates,
        run.selected_validation,
    )


def _publish_training_chunk(
    run: TrainingRun,
    chunk_episode_ids: tuple[int, ...],
    chunk_learner_seconds: float,
    updates_completed_now: int,
    host_state: Any,
    checkpoint_due: bool,
) -> None:
    """Publish one seed after its learner and episode cursor commit together."""
    runtime, learner = run.runtime, run.learner
    config, bundle = runtime.config, run.bundle
    documents = run.documents
    assert run.tracker is not None
    training_metric_summary = _named_metrics(learner.metric_names, run.last_metrics)
    append_metric(
        bundle.path / "metrics.jsonl",
        MetricRecord(
            kind="train",
            split="train",
            step=run.completed_updates,
            sample_count=run.sample_count,
            seed=config.seed,
            episode_ids=tuple(dict.fromkeys(chunk_episode_ids)),
            metrics=training_metric_summary,
            wall_time_seconds=chunk_learner_seconds,
        ),
    )
    if checkpoint_due:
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
    (
        run.gradient_warning_shown,
        run.all_gradients_rejected_warning_shown,
        run.adjoint_warning_shown,
    ) = _warn_about_rejected_environment_gradients(
        training_metric_summary,
        run.completed_updates,
        updates_completed_now,
        run.gradient_warning_shown,
        run.all_gradients_rejected_warning_shown,
        run.adjoint_warning_shown,
    )
    run.tracker.log_chunk(
        run.completed_updates,
        runtime.algorithm_definition.metrics_to_track.select(
            training_metric_summary,
        ),
    )


def _finalize_training(run: TrainingRun) -> float:
    """Publish the final policy, selection and run metadata."""
    runtime, learner, bundle = run.runtime, run.learner, run.bundle
    assert run.tracker is not None and run.training_start is not None
    config = runtime.config
    # Export only inference parameters; optimizer and RNG state remain
    # in the resumable checkpoint.
    policy_artifact = learner.export_policy(
        run.learner_state,
        runtime.environment_metadata,
    )
    final_digest = save_policy_artifact(
        bundle.path / "policies" / "final.msgpack",
        policy_artifact,
        environment_metadata=environment_metadata_document(
            runtime.environment_metadata
        ),
    )
    run.tracker.log_artifact_metadata(
        "final_policy",
        {
            "path": "policies/final.msgpack",
            "format": "sageflex-policy-v1",
            "completed_updates": run.completed_updates,
        },
    )
    if config.selection_strategy == "final":
        write_json_document(
            bundle.path / "selection.json",
            {
                "schema_version": "1.1.0",
                "strategy": "final",
                "selection_criterion": None,
                "rule": "final_training_checkpoint",
                "split": "train",
                "metric": None,
                "score": None,
                "step": run.completed_updates,
                "policy": "policies/final.msgpack",
                "policy_sha256": final_digest,
                "run_identity": bundle.identity.fingerprint,
            },
        )
    elif run.selected_validation is None:
        raise RuntimeError("Validation selection completed without a selected policy.")

    segment_seconds = time.perf_counter() - run.training_start
    timing_details = _cumulative_timing_details(
        previous_learner_seconds=run.previous_learner_seconds,
        previous_validation_seconds=(run.previous_validation_seconds_including_compile),
        previous_end_to_end_seconds=run.previous_end_to_end_seconds,
        learner_seconds_segment=run.learner_seconds_segment,
        validation_seconds_segment=(run.validation_seconds_including_compile_segment),
        end_to_end_seconds_segment=segment_seconds,
    )
    learner_seconds = timing_details["learner_seconds"]
    final_details = {
        "status": "completed",
        **timing_details,
        "completed_updates": run.completed_updates,
        "sample_count": run.sample_count,
        "environment_steps_per_second": (
            run.sample_count / learner_seconds if learner_seconds else 0.0
        ),
        "profile_cache_hit": runtime.episode_provider.profile_cache_hit,
        "data_storage": runtime.episode_provider.data_storage,
        "host_compact_bytes": runtime.episode_provider.compact_bytes,
        "episode_batch_bytes": (
            runtime.episode_provider.episode_batch_bytes
            * (learner.episode_batch_size or config.num_parallel_envs)
            // config.num_parallel_envs
        ),
        "resumed": run.resumed,
        "seed_batch_sizes": list(run.seed_batch_sizes),
        "learner_time_allocation": "equal_share_of_seed_batch",
        "end_to_end_time_scope": (
            "shared_seed_execution" if run.execution_seed_count > 1 else "single_run"
        ),
        "selection": (
            validation.validation_selection_document(
                run.selected_validation,
                config.validation_seeds,
                policy=None,
            )
            if config.selection_strategy == "validation" and run.selected_validation is not None
            else {
                "split": "train",
                "strategy": "final",
                "selection_criterion": None,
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
    config = runtime.config
    current_identity = build_run_identity(
        runtime.algorithm_definition.name,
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
    bundle.update_details(
        {
            "last_resume_operational_config": {
                name: documents.config[name]
                for name in sorted(_OPERATIONAL_CONFIG_FIELDS)
            },
        }
    )
    completed_updates = restored.runner.update_count
    iterator.close()
    iterator = runtime.episode_provider.restore_batches(restored.episode_schedule)
    metrics_path = bundle.path / "metrics.jsonl"
    if not metrics_path.exists():
        raise FileNotFoundError(f"Resumable run has no metrics file: {metrics_path}")
    truncate_metrics(metrics_path, max_step=completed_updates)
    for path in (bundle.path / "episode_batches").glob("*.json"):
        if int(path.stem) > completed_updates:
            path.unlink()
    saved_records = read_metrics(metrics_path)
    last_training = next(
        record for record in reversed(saved_records) if record.kind == "train"
    )
    saved_training_metrics = np.asarray(
        [last_training.metrics[name] for name in learner.metric_names],
        dtype=np.float32,
    )
    best_validation = None
    if config.selection_strategy == "validation":
        best_validation = validation.select_best_validation(
            saved_records,
            config.selection_criterion,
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


def update_seeds(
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
    updated_state, training_metrics = learner.update(
        learner_state, episode_batch.profiles
    )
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
        tuple(
            dict.fromkeys(episode.source_block_id for episode in episode_batch.metadata)
        ),
        restored,
    )


def record_episode_batch(run: TrainingRun, update: int, key, batch) -> None:
    """Record one consumed GradMA/P batch for a paired full-physics baseline."""
    write_json_document(
        run.bundle.path / "episode_batches" / f"{update:08d}.json",
        {
            "update": update,
            "source_block_ids": [episode.source_block_id for episode in batch.metadata],
            "key_data": np.asarray(jax.random.key_data(key)).tolist(),
            "key_impl": str(jax.random.key_impl(key)),
            "key_rule": "episode_gradient_keys-v1",
            "episode_length": run.runtime.environment.episode_length,
            "split": "train",
            "dataset_fingerprint": run.bundle.identity.dataset_fingerprint,
        },
    )


def _verified_config_path(
    config: Any,
    config_path: str | Path | None,
) -> Path | None:
    """Check executed source before copying it as optional provenance."""
    candidate = config_path or getattr(config, "config_source_path", None)
    for loaded_path, loaded_hash in config._loaded_source_hashes.items():
        if not Path(loaded_path).is_file() or file_sha256(loaded_path) != loaded_hash:
            raise ValueError(
                f"Source changed since load_config: {loaded_path}. "
                "Call load_config again before training so the executed code "
                "matches the source saved in the run."
            )
    return None if candidate is None else Path(candidate).resolve()


def _build_run_documents(runtime: ExperimentRuntime) -> _RunDocuments:
    repository = Path(__file__).resolve().parents[3]
    source, source_patch = capture_source_provenance(
        repository,
        collect_runtime_callables(runtime),
        config_path=runtime.config_path,
        loaded_source_hashes=runtime.config._loaded_source_hashes,
    )
    runtime_document = capture_runtime_provenance()
    runtime_document["lockfile"] = lockfile_record(project_root(runtime.config_path))
    return _RunDocuments(
        environment=environment_document(
            runtime.environment_metadata,
            runtime.environment,
        ),
        shapes=shape_document(
            runtime.environment_metadata,
            runtime.environment,
            runtime.episode_provider,
            getattr(runtime.config, "episode_batch_size", None)
            or runtime.config.num_parallel_envs,
        ),
        config=resolved_config_document(runtime.config),
        dataset=dataset_provenance(runtime.episode_provider),
        normalization=normalization_provenance(runtime.episode_provider),
        source=source,
        source_patch=source_patch,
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
    """Create run records and the update-zero resume checkpoint."""
    config = runtime.config
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    label = config.run_name or (
        f"{config.algorithm_name}_{config.environment.__name__}"
    )
    path = (
        project_root(runtime.config_path) / config.runs_directory / f"{timestamp}_{label}"
        if output_directory is None
        else Path(output_directory)
    )
    repository = Path(__file__).resolve().parents[3]
    source_config_path: str | None = None
    if runtime.config_path is not None and runtime.config_path.is_relative_to(
        repository
    ):
        source_config_path = runtime.config_path.relative_to(repository).as_posix()
    original_config = (
        runtime.config_path.read_text(encoding="utf-8")
        if runtime.config_path is not None
        else None
    )
    bundle = RunBundle.create(
        path,
        algorithm=runtime.algorithm_definition.name,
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
            "source_config_text": original_config,
            "data_assignments": to_json_value(
                runtime.episode_provider.data_assignments, compact=True
            ),
        },
        config_text=config_source(config, documents.config),
        tracked_source_patch=documents.source_patch,
    )
    append_metric(
        bundle.path / "metrics.jsonl",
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
        bundle,
        learner,
        initial_learner_state,
        iterator,
        documents.normalization,
        completed_updates=0,
        sample_count=0,
        chunk_count=0,
        config=config,
    )
    return bundle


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
        episode_schedule=iterator.snapshot(),
        normalization=normalization,
    )
    save_checkpoint(
        bundle.path / "checkpoints" / f"resume_{completed_updates:08d}.msgpack",
        checkpoint,
    )
    if config.max_resume_checkpoints is not None:
        prune_resume_checkpoints(
            bundle.path,
            bundle.identity,
            keep=config.max_resume_checkpoints,
        )


def _latest_checkpoint(run_directory: Path) -> Path:
    checkpoints = tuple((run_directory / "checkpoints").glob("resume_*.msgpack"))
    if not checkpoints:
        raise FileNotFoundError(f"No resumable checkpoint found in {run_directory}.")
    return max(checkpoints, key=lambda path: int(path.stem.removeprefix("resume_")))


def _named_metrics(names: tuple[str, ...], values: np.ndarray) -> dict[str, float]:
    return {name: float(values[index]) for index, name in enumerate(names)}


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
        f"Numerics: network={network_text} | jax_x64={bool(jax.config.jax_enable_x64)}"
    )


def print_metrics(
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
    adjoint_warning_shown: bool = False,
) -> tuple[bool, bool, bool]:
    """Report rejected gradients once per severity; return the shown flags."""
    invalid_gradient_fraction = training_metric_summary.get(
        "invalid_environment_gradient_fraction", 0.0
    )
    if invalid_gradient_fraction > 0.0 and not adjoint_warning_shown:
        print(
            "WARNING: Non-finite network adjoint components were replaced with zero "
            f"in {invalid_gradient_fraction:.2%} of environment rollouts in this chunk. "
            "The remaining finite components were retained; environment gradients "
            "may be inaccurate. See invalid_environment_gradient_fraction in metrics.jsonl.",
            file=sys.stderr, flush=True,
        )
        adjoint_warning_shown = True
    rejected_gradient_fraction = training_metric_summary.get(
        "rejected_environment_gradient_fraction", 0.0
    )
    # Float32 means can round an all-rejected batch slightly below 1.
    if (
        rejected_gradient_fraction >= 1.0 - np.finfo(np.float32).eps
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
            "and rejected_environment_gradient_fraction in metrics.jsonl. "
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
    elif rejected_gradient_fraction > 0.0 and not gradient_warning_shown:
        print(
            "WARNING: Skipped environment-gradient rollout rows "
            f"({rejected_gradient_fraction:.2%} in this chunk): "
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
    return gradient_warning_shown, all_gradients_rejected_warning_shown, adjoint_warning_shown


def record_training_chunk(
    runs: Sequence[TrainingRun],
    chunks: tuple[tuple[list[jax.Array], tuple[int, ...]], ...],
    started: float,
    previous_compile_seconds: float,
) -> None:
    """Record metrics and cursors, save checkpoints, and run due validation."""
    publications = []
    for run, (rows, episode_ids) in zip(runs, chunks, strict=True):
        config = run.runtime.config
        completed = len(rows)
        run.completed_updates += completed
        steps = run.learner.steps_per_environment_per_update
        collected_steps = completed * steps
        if run.learner.rollout_episode_length is not None:
            horizon = run.learner.rollout_episode_length
            rollouts_per_episode = (horizon + steps - 1) // steps
            before_episodes, before_fragments = divmod(
                run.completed_updates - completed, rollouts_per_episode
            )
            after_episodes, after_fragments = divmod(
                run.completed_updates, rollouts_per_episode
            )
            collected_steps = (
                (after_episodes - before_episodes) * horizon
                + (after_fragments - before_fragments) * steps
            )
        run.sample_count += collected_steps * (
            run.learner.episode_batch_size or config.num_parallel_envs
        )
        run.chunk_count += 1
        mean_metrics = jnp.mean(jnp.stack(rows), axis=0)
        checkpoint_due = (
            run.chunk_count % config.checkpoint_interval_chunks == 0
            or run.completed_updates == run.learner.total_updates
        )
        if checkpoint_due:
            host_state, run.last_metrics = jax.device_get(
                (run.learner_state, mean_metrics)
            )
        else:
            host_state, run.last_metrics = None, jax.device_get(mean_metrics)
        run.last_metrics = np.asarray(run.last_metrics, dtype=np.float32)
        publications.append((run, episode_ids, completed, host_state, checkpoint_due))
    # Allocate shared device/host work once, not once per seed in sweep totals.
    compile_seconds = (
        sum(run.compile_seconds for run in runs) - previous_compile_seconds
    )
    seconds_per_seed = max(0.0, time.perf_counter() - started - compile_seconds) / len(
        runs
    )
    for run in runs:
        run.learner_seconds_segment += seconds_per_seed
    for (
        run,
        episode_ids,
        completed,
        host_state,
        checkpoint_due,
    ) in publications:
        _publish_training_chunk(
            run,
            episode_ids,
            seconds_per_seed,
            completed,
            host_state,
            checkpoint_due,
        )
        if _validation_due(run):
            _validate_training_run(run)
        print_metrics(
            f"Training seed={config.seed}",
            run.completed_updates,
            run.learner.metric_names,
            run.last_metrics,
        )


def finish_training_runs(runs: Sequence[TrainingRun]) -> tuple[TrainingResult, ...]:
    """Save final policies and one shared execution timing record."""
    results = []
    for run in runs:
        results.append(_finish_training_run(run))
    if len(runs) > 1:
        starts = [run.training_start for run in runs if run.training_start is not None]
        execution = {
            "id": datetime.now(timezone.utc).isoformat(),
            "seeds": [run.runtime.config.seed for run in runs],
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
