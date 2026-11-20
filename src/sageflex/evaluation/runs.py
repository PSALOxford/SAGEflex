"""Evaluate, replay and inspect selected policies from saved runs."""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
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
)
from sageflex.evaluation.rollouts import iter_policy_rollouts
from sageflex.algorithm_tools.artifacts import (
    MetricRecord,
    RunBundle,
    build_run_identity,
    environment_metadata_document,
    evaluation_report_fingerprint,
    file_sha256,
    fingerprint_json,
    load_policy_artifact,
    read_metrics,
    replace_evaluation_metrics,
    resolve_run_artifact,
    without_wall_times,
    write_json_document,
)
from sageflex.algorithm_tools.provenance import (
    capture_runtime_provenance,
    resolved_config_document,
    to_json_value,
)
from sageflex.api import build_experiment
from sageflex.algorithm_tools.tracking import create_experiment_tracker
from sageflex.algorithm_tools.configuration import load_config

if TYPE_CHECKING:
    from matplotlib.animation import FuncAnimation

    from sageflex.algorithms.api import Policy
    from sageflex.api import ExperimentRuntime
    from sageflex.viz_tools.animation import AnimationTopology


def run_evaluation(
    run_directory: str | PathLike[str],
    *,
    evaluation_seeds: Sequence[int] | None = None,
    mode: str = "independent",
    deterministic: bool = True,
    nominal_reset: bool = False,
    max_episodes: int | None = None,
    data_path: str | PathLike[str] | None = None,
) -> EvaluationResult:
    """Load, verify, and evaluate only the policy stored in ``run_directory``."""
    bundle = RunBundle.open(run_directory)
    config_path = bundle.path / "config.py"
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

    with build_experiment(
        config,
        purpose="evaluation",
        config_path=config_path,
        data_path=resolved_data_path,
        saved_split_episode_ids=dataset_document["split_episode_ids"],
    ) as runtime:
        verify_run_compatibility(bundle, runtime)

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
            constraint_mode=config.constraint_mode,
            constraint_penalties=config.constraint_penalties,
            batch_size=config.evaluation_batch_size,
            initial_state_arrays=(
                runtime.environment.initial_state_arrays(use_random_perturbation=False)
                if nominal_reset else None
            ),
        )
        evaluation_runtime = capture_runtime_provenance()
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
        if without_wall_times(existing_report) != without_wall_times(report):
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
        f"Evaluation | mode={evaluation.mode} | seeds={len(evaluation.per_seed)} | "
        f"episodes={evaluation.aggregate.episode_count} | "
        f"economic_cost_mean={evaluation.aggregate.economic_cost_mean:.4f}"
    )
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
) -> None:
    """Compare the saved scientific identity with the reconstructed experiment."""
    from sageflex.algorithm_tools.provenance import (
        capture_source_provenance,
        collect_runtime_callables,
        dataset_provenance,
        environment_document,
        normalization_provenance,
        resolved_config_document,
        shape_document,
    )

    repository = Path(__file__).resolve().parents[3]
    source, _, _ = capture_source_provenance(
        repository,
        collect_runtime_callables(runtime),
        config_path=runtime.config_path,
    )
    current = build_run_identity(
        runtime.algorithm_definition.name,
        environment_document(
            runtime.environment_metadata,
            runtime.environment,
        ),
        shape_document(
            runtime.environment_metadata,
            runtime.environment,
            runtime.episode_provider,
            getattr(runtime.config, "episode_batch_size", None)
            or runtime.config.num_parallel_envs,
        ),
        normalization_provenance(runtime.episode_provider),
        resolved_config_document(runtime.config),
        dataset_provenance(runtime.episode_provider),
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
        source_hint = ""
        if "source_fingerprint" in mismatches:
            recorded_source = json.loads(
                (bundle.path / "source.json").read_text(encoding="utf-8")
            )["source"]
            source_hint = (
                ". Package or captured local source contents differ; use the "
                "recorded implementation. Git history and outside-package "
                "documentation are not part of this execution check."
                if "package_tree_sha256" in recorded_source
                else ". This legacy run has no portable package-content identity; "
                "use its recorded exact source/version. It is not upgraded automatically."
            )
        raise ValueError(
            "Run evaluation compatibility mismatch: "
            + ", ".join(mismatches)
            + source_hint
        )


def selected_policy_path(run_directory: Path) -> Path:
    """Resolve selection.json to a policy file inside the run directory."""
    selection_path = run_directory / "selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    return resolve_run_artifact(
        run_directory,
        selection["policy"],
        label="selection.json policy",
    )


def load_selected_policy(
    bundle: RunBundle,
    runtime: ExperimentRuntime,
) -> tuple[Policy, Path, str]:
    """Load the selected policy and return its path and exact file hash."""
    algorithm = runtime.algorithm_definition
    policy_path = selected_policy_path(bundle.path)
    stored = load_policy_artifact(
        policy_path,
        expected_algorithm=algorithm.name,
        expected_environment_metadata=environment_metadata_document(
            runtime.environment_metadata
        ),
        decode_policy_config=algorithm.decode_policy_config,
    )
    policy = algorithm.load_policy(stored.policy, runtime.environment_metadata)
    return policy, policy_path, stored.artifact_sha256


def read_latest_evaluation(run_path: Path) -> dict[str, Any]:
    """Read the latest report and check its immutable content identity."""
    latest_path = run_path / "evaluation.json"
    if not latest_path.is_file():
        raise FileNotFoundError(
            f"No test evaluation is available at {latest_path}. Run "
            f"'sageflex evaluate {run_path}' before plotting saved-run results."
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
            "'sageflex evaluate RUN --mode independent' first."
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
    deterministic = protocol["deterministic"]

    config_path = bundle.path / "config.py"
    config = load_config(str(config_path))
    dataset_document = json.loads(
        (bundle.path / "dataset.json").read_text(encoding="utf-8")
    )["dataset"]
    resolved_data_path = data_path or dataset_document["local_path"]
    with build_experiment(
        config,
        purpose="evaluation",
        config_path=config_path,
        data_path=resolved_data_path,
        saved_split_episode_ids=dataset_document["split_episode_ids"],
    ) as runtime:
        verify_run_compatibility(bundle, runtime)
        policy, _, _ = load_selected_policy(bundle, runtime)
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


def animate_run(
    run_directory: str | Path,
    *,
    save_path: str | Path,
    evaluation_seed: int = 1001,
    episode_index: int = 0,
    topology: AnimationTopology | None = None,
    fps: int = 8,
    frame_stride: int = 1,
    dpi: int = 110,
    show: bool = False,
    show_device_history: bool = False,
) -> FuncAnimation:
    """Replay a saved policy deterministically and export one dispatch animation.

    Parameters
    ----------
    run_directory : str or pathlib.Path
        Complete run with a selected inference policy and compatible source/data.
    save_path : str or pathlib.Path
        Output GIF or MP4 path. GIF uses Pillow; MP4 requires FFmpeg.
    evaluation_seed : int, default 1001
        Seed for an independent physical reset. Inference is deterministic.
    episode_index : int, default 0
        Zero-based index within the held-out test split.
    topology : AnimationTopology, optional
        Explicit drawing layout. ``None`` uses built-in electrical topology
        where available, otherwise agent/device ownership.
    fps : int, default 8
        Animation frames per second, not the physical simulation timestep.
    frame_stride : int, default 1
        Display every nth frame. Recorded data and histories are not discarded.
    dpi : int, default 110
        Export resolution in dots per inch.
    show : bool, default False
        Display the Matplotlib figure interactively.
    show_device_history : bool, default False
        Add capacity-weighted battery SOC (%), mean indoor temperature (deg C)
        and total generator power (kW). Missing types leave blank panels.

    Returns
    -------
    animation : matplotlib.animation.FuncAnimation
        Animation object; retain it for notebook display.

    Notes
    -----
    Reads the run/data, checks saved identities, replays physics and writes
    the animation on the host. No prior evaluation report is required. This
    single episode is not an aggregate evaluation or a policy-selection step.
    Use ``sageflex.evaluate`` for test metrics across episodes and seeds.
    """
    import json

    from sageflex.evaluation.rollouts import collect_policy_rollout
    from sageflex.networks.distribution import DistributionNetwork
    from sageflex.networks.transmission_distribution import (
        TransmissionDistributionNetwork,
    )
    from sageflex.viz_tools.animation import animate_rollout

    bundle = RunBundle.open(run_directory)
    config_path = bundle.path / "config.py"
    config = load_config(config_path)
    dataset = json.loads((bundle.path / "dataset.json").read_text())["dataset"]
    with build_experiment(
        config,
        purpose="evaluation",
        config_path=config_path,
        data_path=dataset["local_path"],
        saved_split_episode_ids=dataset["split_episode_ids"],
    ) as runtime:
        verify_run_compatibility(bundle, runtime)
        policy, _, _ = load_selected_policy(bundle, runtime)
        rollout = collect_policy_rollout(
            runtime.environment,
            policy,
            evaluation_seed=evaluation_seed,
            episode_index=episode_index,
            deterministic=True,
            include_grid_telemetry=topology is None
            and isinstance(
                runtime.environment.network,
                (DistributionNetwork, TransmissionDistributionNetwork),
            ),
        )
        return animate_rollout(
            runtime.environment,
            rollout,
            topology=topology,
            title=config.environment.__name__,
            show_device_history=show_device_history,
            save_path=save_path,
            fps=fps,
            frame_stride=frame_stride,
            dpi=dpi,
            show=show,
        )
