"""Evaluate, replay and inspect selected policies from saved runs."""

from __future__ import annotations

import json
from operator import index
import warnings
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from functools import partial
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any

import jax
import numpy as np

from sageflex.data.providers import BaseEpisodeProvider
from sageflex.data.scenario import EpisodeBatchWithMetadata
from sageflex.evaluation.policy import (
    EvaluationResult,
    aggregate_metrics,
    evaluate_policy,
    format_policy_metrics,
)
from sageflex.evaluation.rollouts import iter_policy_rollouts
from sageflex.algorithm_tools.artifacts import (
    MetricRecord,
    RunBundle,
    _identity_config_document,
    _portable_dataset_document,
    array_document,
    environment_metadata_document,
    evaluation_report_fingerprint,
    execution_source_fingerprint,
    file_sha256,
    fingerprint_json,
    load_policy_artifact,
    read_metrics,
    replace_evaluation_metrics,
    resolve_run_artifact,
    write_json_document,
)
from sageflex.algorithm_tools.provenance import (
    capture_runtime_provenance,
    dataset_provenance,
    project_source_hashes,
    resolved_config_document,
    to_json_value,
)
from sageflex.api import animate_run as animate_run, build_experiment
from sageflex.algorithm_tools.tracking import create_experiment_tracker
from sageflex.algorithm_tools.configuration import load_config

if TYPE_CHECKING:
    from sageflex.algorithms.api import Policy
    from sageflex.api import ExperimentRuntime


@contextmanager
def open_evaluation_runtime(
    bundle: RunBundle, *, data_path: str | PathLike[str] | None = None,
    strict_source: bool = False, expected_dataset: str | None = None,
) -> Iterator[ExperimentRuntime]:
    """Use the training transforms on new profiles or replay the last evaluation."""
    if data_path is None:
        report = read_latest_evaluation(bundle.path)
        data_path = report["dataset"]["local_path"]
        expected_dataset = report["protocol"]["dataset_fingerprint"]
    metadata = json.loads((bundle.path / "metadata.json").read_text(encoding="utf-8"))
    normalization = metadata["normalization"]
    statistics = {}
    for name, vector in normalization["parameters"].items():
        if isinstance(vector, dict):
            path = resolve_run_artifact(bundle.path, vector["__sageflex_artifact__"]["path"])
            statistics[name] = np.load(path, allow_pickle=False, mmap_mode="r")
        else:
            statistics[name] = np.asarray(vector, dtype=np.float32)
    config = load_config(bundle.path / "config.py", recorded_files=bundle.project_files)
    with build_experiment(
        config, purpose="evaluation",
        data_path=data_path,
        normalization_stats=statistics,
    ) as runtime:
        if expected_dataset is not None:
            dataset = dataset_provenance(runtime.episode_provider).to_document()
            if fingerprint_json(_portable_dataset_document(dataset)) != expected_dataset:
                raise ValueError("Replay dataset does not match the recorded evaluation.")
        actual = runtime.episode_provider.get_normalization_stats("train")
        if fingerprint_json({key: array_document(v) for key, v in actual.items()}) != fingerprint_json(
            normalization["parameters"]
        ):
            raise ValueError("Evaluation must use the saved training normalization.")
        runtime.evaluation_source = verify_run_compatibility(bundle, runtime, strict_source=strict_source)
        yield runtime


def run_evaluation(
    run_directory: str | PathLike[str],
    *,
    evaluation_seeds: Sequence[int] | None = None,
    mode: str = "independent",
    deterministic: bool = True,
    nominal_reset: bool = False,
    max_episodes: int | None = None,
    strict_source: bool = False,
    data_path: str | PathLike[str],
) -> EvaluationResult:
    """Load, verify, and evaluate only the policy stored in ``run_directory``."""
    bundle = RunBundle.open(run_directory)
    if max_episodes is not None:
        max_episodes = index(max_episodes)
        if max_episodes <= 0:
            raise ValueError("max_episodes must be positive.")

    with open_evaluation_runtime(bundle, data_path=Path(data_path), strict_source=strict_source) as runtime:
        config = runtime.config
        seeds = (config.evaluation_seed,) if evaluation_seeds is None else tuple(evaluation_seeds)

        policy, policy_path, selected_policy_sha256 = load_selected_policy(
            bundle,
            runtime,
        )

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
            primal_dual=config.primal_dual,
            constraint_penalties=config.constraint_penalties,
            batch_size=config.evaluation_batch_size,
            initial_state_arrays=(
                runtime.environment.initial_state_arrays(use_random_perturbation=False)
                if nominal_reset else None
            ),
        )
        dataset = dataset_provenance(runtime.episode_provider).to_document()
        evaluation_runtime = capture_runtime_provenance()
        evaluation_runtime["source"] = runtime.evaluation_source
        if config._loaded_source_hashes:
            evaluation_runtime["source"]["project_files"] = project_source_hashes(
                runtime.config_path, config._loaded_source_hashes
            )
    if file_sha256(policy_path) != selected_policy_sha256:
        raise ValueError("Selected policy changed while evaluation was running.")
    completed_updates = _completed_updates(bundle.path)
    metrics_path = bundle.path / "metrics.jsonl"
    protocol = _evaluation_protocol(
        evaluation,
        max_episodes=max_episodes,
        selected_policy=(policy_path.relative_to(bundle.path.resolve()).as_posix()),
        selected_policy_sha256=selected_policy_sha256,
    )
    report = to_json_value(evaluation, path="evaluation")
    report["dataset"] = dataset
    protocol["dataset_fingerprint"] = fingerprint_json(_portable_dataset_document(dataset))
    protocol["nominal_reset"] = nominal_reset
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
        existing_report = json.loads(immutable_report.read_text(encoding="utf-8"))
        if (
            existing_report.get("evaluation_id") != evaluation_id
            or evaluation_report_fingerprint(existing_report) != evaluation_id
        ):
            raise ValueError(
                "Existing immutable evaluation report differs from its "
                "content identity."
            )
        report = existing_report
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

        if not immutable_report.is_file():
            write_json_document(immutable_report, report)
        # This explicit latest copy preserves the convenient stable path while
        # every execution-specific report remains immutable and addressable.
        write_json_document(bundle.path / "evaluation.json", report)

        tracker.log_artifact_metadata(
            f"evaluation_report_{evaluation_id}",
            {
                "path": report_relative_path,
                "evaluation_id": evaluation_id,
                "mode": evaluation.mode,
                "seed_count": len(evaluation.per_seed),
            },
        )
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
    finally:
        tracker.finish()
    print(
        f"Evaluation completed: {evaluation.aggregate.episode_count} episodes in "
        f"{evaluation.wall_time_seconds:.2f}s"
    )
    print(
        f"Test | seeds={len(evaluation.per_seed)} | mode={evaluation.mode} | "
        f"deterministic={evaluation.deterministic}"
    )
    print(format_policy_metrics(evaluation.aggregate))
    print(f"Report: {bundle.path / report_relative_path}")
    return evaluation


def _evaluation_protocol(
    evaluation: EvaluationResult,
    *,
    max_episodes: int | None,
    selected_policy: str,
    selected_policy_sha256: str,
) -> dict[str, Any]:
    """Describe the policy, evaluator settings, and exact episode population."""
    return {
        "schema_version": "1.1.0",
        "mode": evaluation.mode,
        "primal_dual": evaluation.primal_dual,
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
        episode_count = provider.get_split_episode_count("test")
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
                    profiles=jax.tree.map(
                        lambda rows: rows[:remaining], batch.profiles
                    ),
                    metadata=batch.metadata[:remaining],
                )
            episode_count += len(batch.metadata)
            yield batch
    finally:
        iterator.close()


def verify_run_compatibility(
    bundle: RunBundle,
    runtime: ExperimentRuntime,
    *,
    strict_source: bool = False,
) -> dict[str, Any]:
    """Require compatible scientific inputs and report the executing source."""
    from sageflex.algorithm_tools.provenance import (
        capture_source_provenance,
        collect_runtime_callables,
        environment_document,
    )

    repository = Path(__file__).resolve().parents[3]
    source, _ = capture_source_provenance(
        repository,
        collect_runtime_callables(runtime),
        config_path=runtime.config_path,
        loaded_source_hashes=runtime.config._loaded_source_hashes,
    )
    # The learner batch layout and training dataset belong to resume, not evaluation.
    current = {
        "algorithm": runtime.algorithm_definition.name,
        "environment_fingerprint": fingerprint_json(
            environment_document(runtime.environment_metadata, runtime.environment)
        ),
        "config_fingerprint": fingerprint_json(
            _identity_config_document(resolved_config_document(runtime.config))
        ),
    }
    mismatches = [
        field for field, actual in current.items() if actual != getattr(bundle.identity, field)
    ]
    if execution_source_fingerprint(source.to_document()) != bundle.identity.source_fingerprint:
        recorded = json.loads((bundle.path / "source.json").read_text(encoding="utf-8"))["source"]
        if strict_source or execution_source_fingerprint(
            recorded, strict=False
        ) != execution_source_fingerprint(source.to_document(), strict=False):
            mismatches.append("source_fingerprint")
        elif not mismatches:
            warnings.warn(
                "SAGEflex package contents differ from training. Selected implementations "
                "match, but scientific equivalence of their dependencies is unverified. "
                "Use strict_source=True to require the original package.",
                RuntimeWarning, stacklevel=2,
            )
    if mismatches:
        raise ValueError("Run evaluation compatibility mismatch: " + ", ".join(mismatches))
    return source.to_document()


def load_selected_policy(
    bundle: RunBundle,
    runtime: ExperimentRuntime,
) -> tuple[Policy, Path, str]:
    """Load the selected policy and return its path and exact file hash."""
    algorithm = runtime.algorithm_definition
    selection = json.loads((bundle.path / "selection.json").read_text(encoding="utf-8"))
    policy_path = resolve_run_artifact(
        bundle.path, selection["policy"], label="selection.json policy"
    )
    stored = load_policy_artifact(
        policy_path,
        expected_algorithm=algorithm.name,
        expected_environment_metadata=environment_metadata_document(
            runtime.environment_metadata
        ),
        decode_policy_config=algorithm.decode_policy_config,
    )
    if "run_identity" not in selection:
        metadata = json.loads((bundle.path / "metadata.json").read_text(encoding="utf-8"))
        if "source_sha256" in metadata:
            raise ValueError("Missing run identity in the selected training artifact.")
        warnings.warn(
            "This run predates saved selection hashes. The training policy identity "
            "cannot be independently verified.", RuntimeWarning, stacklevel=2,
        )
    elif (
        selection["run_identity"] != bundle.identity.fingerprint
        or selection["policy_sha256"] != stored.artifact_sha256
    ):
        raise ValueError("Selected policy does not match the recorded training artifact.")
    policy = algorithm.load_policy(stored.policy, runtime.environment_metadata)
    return policy, policy_path, stored.artifact_sha256


def read_latest_evaluation(run_path: Path) -> dict[str, Any]:
    """Read the latest report and check its immutable content identity."""
    latest_path = run_path / "evaluation.json"
    if not latest_path.is_file():
        raise FileNotFoundError(
            f"No test evaluation is available at {latest_path}. Run "
            f"'sageflex evaluate {run_path} --data-path DATASET' before plotting saved-run results."
        )
    latest = json.loads(latest_path.read_text(encoding="utf-8"))
    evaluation_id = latest.get("evaluation_id")
    protocol = latest.get("protocol")
    if (
        not isinstance(evaluation_id, str)
        or not evaluation_id
        or not isinstance(protocol, dict)
        or evaluation_report_fingerprint(latest) != evaluation_id
    ):
        raise ValueError("evaluation.json has an invalid evaluation identity.")
    # Version 1.1 binds results, execution and protocol in the report itself.
    if latest["schema_version"] == "1.1.0":
        return latest
    immutable_path = run_path / "evaluations" / f"{evaluation_id}.json"
    if not immutable_path.is_file():
        raise FileNotFoundError(
            f"The immutable evaluation report is unavailable: {immutable_path}."
        )
    immutable = json.loads(immutable_path.read_text(encoding="utf-8"))
    if immutable != latest:
        raise ValueError(
            "evaluation.json does not match its immutable evaluation report."
        )
    return immutable


def _replayed_economic_cost(rollout: Any) -> float:
    agent_cost = np.asarray(rollout.time_steps.costs.raw_agent, dtype=np.float32)
    global_cost = np.asarray(
        rollout.time_steps.costs.raw_global_extra, dtype=np.float32
    )
    step_cost = np.sum(agent_cost, axis=1, dtype=np.float32) + global_cost
    return float(np.sum(step_cost, dtype=np.float64))


def plot_dispatch(
    run_directory: str | PathLike[str],
    *,
    evaluation_seed: int | None = None,
    episode_index: int = 0,
    output_path: str | PathLike[str] | None = None,
    data_path: str | PathLike[str] | None = None,
    agents: list[str] | None = None,
) -> Path:
    """Replay a test episode using the latest evaluation settings and plot it."""
    return plot_dispatches(
        run_directory,
        episode_indices=(episode_index,),
        evaluation_seed=evaluation_seed,
        output_paths=None if output_path is None else (output_path,),
        data_path=data_path,
        agents=agents,
    )[0]


def plot_dispatches(
    run_directory: str | PathLike[str],
    *,
    evaluation_seed: int | None = None,
    episode_indices: Sequence[int],
    output_paths: Sequence[str | PathLike[str]] | None = None,
    data_path: str | PathLike[str] | None = None,
    agents: list[str] | None = None,
) -> tuple[Path, ...]:
    """Plot several episodes with one environment/provider/policy construction.

    Optional output paths correspond one-to-one with the requested indices.
    Use a distinct output path for each requested episode. Replay is
    chronological; returned paths retain the requested order.
    """
    from sageflex.viz_tools.dispatch import plot_dispatch as plot_dispatch_trace

    bundle = RunBundle.open(run_directory)
    report = read_latest_evaluation(bundle.path)
    if report["protocol"].get("mode") != "independent":
        raise ValueError(
            "plot-dispatch currently requires an independent evaluation; run "
            "'sageflex evaluate RUN --data-path DATASET --mode independent' first."
        )
    selected_seed = (
        report["per_seed"][0]["seed"] if evaluation_seed is None else evaluation_seed
    )
    positions_by_episode: dict[int, list[int]] = {}
    for position, episode_index in enumerate(episode_indices):
        positions_by_episode.setdefault(episode_index, []).append(position)
    saved_paths = tuple(
        (
            bundle.path
            / f"dispatch_test_seed{selected_seed}_episode{episode_index}.png"
            if output_paths is None
            else Path(output_paths[position])
        ).resolve()
        for position, episode_index in enumerate(episode_indices)
    )
    protocol = report["protocol"]
    evaluated = {
        episode["episode_index"]
        for entry in protocol["episodes_by_seed"] if entry["seed"] == selected_seed
        for episode in entry["episodes"]
    }
    if not evaluated.issuperset(episode_indices):
        raise ValueError("Dispatch replay requires episodes evaluated with the requested seed.")
    deterministic = protocol["deterministic"]

    with open_evaluation_runtime(
        bundle, data_path=data_path or report["dataset"]["local_path"],
        expected_dataset=protocol["dataset_fingerprint"],
    ) as runtime:
        policy, _, policy_digest = load_selected_policy(bundle, runtime)
        if (
            report["run_identity"] != bundle.identity.to_document()
            or protocol["selected_policy_sha256"] != policy_digest
        ):
            raise ValueError("Dispatch replay requires the evaluated run and selected policy.")
        selected_step = json.loads(
            (bundle.path / "selection.json").read_text(encoding="utf-8")
        )["step"]
        rollouts = iter_policy_rollouts(
            runtime.environment,
            policy,
            evaluation_seed=selected_seed,
            episode_indices=episode_indices,
            deterministic=deterministic,
            initial_state_arrays=(
                runtime.environment.initial_state_arrays(use_random_perturbation=False)
                if report["protocol"].get("nominal_reset", False) else None
            ),
        )
        for rollout in rollouts:
            episode_index = rollout.episode_index
            positions = positions_by_episode[episode_index]
            source_id = runtime.episode_provider.get_split_episode_ids("test")[episode_index]
            replayed_cost = _replayed_economic_cost(rollout)
            title = (
                f"Selected policy dispatch — test seed {selected_seed}, "
                f"episode {episode_index}, source block {source_id}\n"
                f"checkpoint {selected_step}, episode economic cost "
                f"{replayed_cost:.2f} GBP"
            )
            for position in positions:
                destination = saved_paths[position]
                plot_dispatch_trace(
                    runtime.environment,
                    rollout,
                    save_path=destination,
                    title=title,
                    agents=agents,
                )
                print(
                    f"Dispatch | seed={selected_seed} | episode={episode_index} | "
                    f"economic_cost={replayed_cost:.4f} GBP"
                )
                print(f"Figure: {destination}")
            del rollout

    return saved_paths
