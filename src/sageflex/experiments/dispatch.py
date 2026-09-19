"""Replay and plot one evaluated selected-policy test dispatch."""

from __future__ import annotations

import json
from collections.abc import Sequence
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np

from sageflex.utils.config_loader import load_config
from sageflex.viz.dispatch import plot_dispatch as plot_dispatch_trace
from sageflex.viz.rollouts import collect_policy_rollout

from .artifacts import (
    RunBundle,
    environment_metadata_document,
    evaluation_report_fingerprint,
    file_sha256,
    load_policy_artifact,
)
from .evaluation import (
    _resolve_config_path,
    _selected_policy_path,
    _verify_run_compatibility,
)
from .runtime import build_experiment


def _latest_evaluation(run_path: Path) -> dict[str, Any]:
    latest_path = run_path / "evaluation.json"
    if not latest_path.is_file():
        raise FileNotFoundError(
            f"No test evaluation is available at {latest_path}. Run "
            f"'sageflex evaluate {run_path}' before plotting dispatch."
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
    if protocol.get("mode") != "independent":
        raise ValueError(
            "plot-dispatch currently requires an independent evaluation; run "
            "'sageflex evaluate RUN --mode independent' first."
        )
    return immutable


def _selected_episode(
    report: dict[str, Any],
    *,
    evaluation_seed: int | None,
    episode_index: int,
) -> tuple[int, dict[str, Any], dict[str, Any]]:
    if isinstance(episode_index, bool) or not isinstance(episode_index, int):
        raise TypeError("episode_index must be an integer.")
    if episode_index < 0:
        raise ValueError("episode_index must be non-negative.")
    per_seed = report.get("per_seed")
    if not isinstance(per_seed, list) or not per_seed:
        raise ValueError("Evaluation report has no per-seed episode results.")
    available_seeds = tuple(seed_record.get("seed") for seed_record in per_seed)
    if any(type(seed) is not int for seed in available_seeds):
        raise ValueError("Evaluation report contains an invalid seed.")
    if evaluation_seed is None:
        selected_seed = available_seeds[0]
    else:
        if isinstance(evaluation_seed, bool) or not isinstance(evaluation_seed, int):
            raise TypeError("evaluation_seed must be an integer.")
        selected_seed = evaluation_seed
    if selected_seed not in available_seeds:
        raise ValueError(
            f"Seed {selected_seed} is not in the latest evaluation; available "
            f"seeds are {available_seeds}."
        )
    seed_result = per_seed[available_seeds.index(selected_seed)]
    episodes = seed_result.get("episodes")
    if not isinstance(episodes, list):
        raise ValueError("Evaluation report seed result has no episode list.")
    matching_episodes = [
        episode
        for episode in episodes
        if episode.get("episode_index") == episode_index
    ]
    if len(matching_episodes) != 1:
        available_episode_indices = tuple(
            episode.get("episode_index") for episode in episodes
        )
        raise ValueError(
            f"Episode {episode_index} is not in seed {selected_seed}'s latest "
            "evaluation; available episode indices are "
            f"{available_episode_indices}."
        )

    protocol_seeds = report["protocol"].get("episodes_by_seed")
    if not isinstance(protocol_seeds, list):
        raise ValueError("Evaluation protocol has no episode population.")
    matching_protocol_seed_records = [
        seed_record
        for seed_record in protocol_seeds
        if seed_record.get("seed") == selected_seed
    ]
    if len(matching_protocol_seed_records) != 1:
        raise ValueError("Evaluation protocol does not identify the selected seed.")
    protocol_episodes = matching_protocol_seed_records[0].get("episodes")
    if not isinstance(protocol_episodes, list):
        raise ValueError("Evaluation protocol has no selected-seed episodes.")
    matching_protocol_episodes = [
        episode
        for episode in protocol_episodes
        if episode.get("episode_index") == episode_index
    ]
    if len(matching_protocol_episodes) != 1:
        raise ValueError("Evaluation protocol does not identify the selected episode.")
    return selected_seed, matching_episodes[0], matching_protocol_episodes[0]


def _replayed_economic_cost(rollout: Any) -> float:
    agent_cost = np.asarray(
        rollout.time_steps.costs.raw_agent, dtype=np.float32
    )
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
    """Replay one latest evaluated test episode and save its physical dispatch."""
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

    Each episode retains the same replay checks as :func:`plot_dispatch`.
    Optional output paths correspond one-to-one with the requested indices.
    """
    if not episode_indices:
        raise ValueError("episode_indices must contain at least one episode.")
    if output_paths is not None and len(output_paths) != len(episode_indices):
        raise ValueError("output_paths must match the number of episode_indices.")
    bundle = RunBundle.open(run_directory)
    report = _latest_evaluation(bundle.path)
    if report.get("run_identity") != bundle.identity.to_document():
        raise ValueError(
            "The latest evaluation report belongs to a different run identity."
        )
    selected_episodes = [
        _selected_episode(report, evaluation_seed=evaluation_seed, episode_index=index)
        for index in episode_indices
    ]
    saved_paths = []
    protocol = report["protocol"]
    deterministic = protocol.get("deterministic")
    if type(deterministic) is not bool:
        raise ValueError("Evaluation protocol deterministic must be a Boolean.")

    config_path = _resolve_config_path(bundle.path)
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
        _verify_run_compatibility(bundle, runtime)
        policy_path = _selected_policy_path(bundle.path)
        selected_policy = policy_path.relative_to(bundle.path.resolve()).as_posix()
        selected_policy_sha256 = file_sha256(policy_path)
        if (
            protocol.get("selected_policy") != selected_policy
            or protocol.get("selected_policy_sha256") != selected_policy_sha256
        ):
            raise ValueError(
                "The latest evaluation was produced by a different selected "
                "policy artifact; run evaluation again before plotting."
            )
        algorithm_definition = runtime.resolved.algorithm_definition
        stored = load_policy_artifact(
            policy_path,
            expected_algorithm=algorithm_definition.name,
            expected_environment_metadata=environment_metadata_document(
                runtime.environment_metadata
            ),
            decode_policy_config=algorithm_definition.decode_policy_config,
        )
        if stored.artifact_sha256 != selected_policy_sha256:
            raise ValueError("The selected policy changed while it was being loaded.")
        policy = algorithm_definition.load_policy(
            stored.policy,
            runtime.environment_metadata,
        )
        for position, (episode_index, selected_episode) in enumerate(
            zip(episode_indices, selected_episodes, strict=True)
        ):
            selected_seed, expected_episode, protocol_episode = selected_episode
            output_path = None if output_paths is None else output_paths[position]
            rollout = collect_policy_rollout(
                runtime.environment,
                policy,
                evaluation_seed=selected_seed,
                episode_index=episode_index,
                deterministic=deterministic,
            )
            metadata = runtime.episode_provider.get_episode_metadata(
                episode_index, split="test"
            )
            observed_metadata = {
                "episode_index": episode_index,
                "source_block_id": metadata.source_block_id,
                "timeline_start": metadata.timeline_start,
                "timeline_end": metadata.timeline_end,
                "manifest_step": metadata.manifest_step,
            }
            if observed_metadata != protocol_episode:
                raise ValueError(
                    "The replayed test episode timeline differs from the immutable "
                    "evaluation protocol."
                )
            replayed_boundary = (
                rollout.num_steps,
                bool(np.asarray(rollout.time_steps.terminated)[-1]),
                bool(np.asarray(rollout.time_steps.truncated)[-1]),
            )
            reported_boundary = (
                expected_episode.get("step_count"),
                expected_episode.get("terminated"),
                expected_episode.get("truncated"),
            )
            if replayed_boundary != reported_boundary:
                raise ValueError(
                    "The replayed step count or episode boundary differs from the "
                    "immutable evaluation report."
                )
            replayed_cost = _replayed_economic_cost(rollout)
            expected_cost = expected_episode.get("economic_cost")
            if type(expected_cost) not in {int, float} or not np.isclose(
                replayed_cost,
                float(expected_cost),
                rtol=1e-5,
                atol=1e-5,
            ):
                raise ValueError(
                    "Replayed episode cost does not match the immutable evaluation "
                    f"report: replay={replayed_cost}, report={expected_cost}."
                )
            selected_step = json.loads(
                (bundle.path / "selection.json").read_text(encoding="utf-8")
            )["step"]
            destination = (
                bundle.path
                / f"dispatch_test_seed{selected_seed}_episode{episode_index}.png"
                if output_path is None
                else Path(output_path)
            )
            title = (
                f"Selected policy dispatch — test seed {selected_seed}, "
                f"episode {episode_index}, source block {metadata.source_block_id}\n"
                f"checkpoint {selected_step}, episode economic cost "
                f"{replayed_cost:.2f} GBP"
            )
            if file_sha256(policy_path) != selected_policy_sha256:
                raise ValueError("The selected policy changed during dispatch replay.")
            saved_path = plot_dispatch_trace(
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
            print(f"Figure: {saved_path}")
            saved_paths.append(saved_path)

    return tuple(saved_paths)
