"""Compare fresh standalone and SAGEflex IEEE-123 GradMA experiments."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SCHEMA_VERSION = "1.1.0"
ALGORITHMS = ("gradmap", "gradma")
EPISODE_STEPS = 96
VOLTAGE_MINIMUM_PU = 0.95
VOLTAGE_MAXIMUM_PU = 1.05
STANDALONE_VOLTAGE_NORMALISATION_PU = (
    (VOLTAGE_MAXIMUM_PU - VOLTAGE_MINIMUM_PU) / 2.0 * EPISODE_STEPS
)
FIGURE_FILENAMES = (
    "learning_comparison.png",
    "heldout_comparison.png",
    "dispatch_comparison.png",
)


def _one_file(directory: Path, pattern: str) -> Path:
    matches = tuple(directory.rglob(pattern))
    if len(matches) != 1:
        raise ValueError(
            f"Expected one {pattern!r} below {directory}, found {len(matches)}."
        )
    return matches[0]


def _read_json(path: Path) -> dict[str, Any]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return document


def _standalone_record(
    run_directory: Path,
    *,
    compile_seconds: float,
) -> dict[str, Any]:
    history_path = _one_file(run_directory, "*_history.npz")
    timing_path = _one_file(run_directory, "*_primal_cost_time_*.csv")
    summary_path = _one_file(run_directory, "consecutive_eval_*_summary.json")
    daily_path = _one_file(run_directory, "consecutive_eval_*_daily_metrics.csv")
    dispatch_path = _one_file(run_directory, "consecutive_eval_*_actions_dispatch.npz")

    with np.load(history_path) as history:
        training_cost = np.asarray(history["cost"], dtype=np.float64)
        training_voltage_violation = np.asarray(
            history["v_vio"], dtype=np.float64
        )
    timing = pd.read_csv(timing_path)
    daily = pd.read_csv(daily_path)
    summary = _read_json(summary_path)
    if training_cost.size == 0 or timing.empty or daily.empty:
        raise ValueError(f"Standalone run is incomplete: {run_directory}")
    normalized_voltage_magnitude = float(
        summary["voltage_violation_magnitude"]
    )

    return {
        "run_directory": str(run_directory.resolve()),
        "compile_seconds": float(compile_seconds),
        "training_seconds": float(timing["wall_time_sec"].iloc[-1]),
        "training_updates": int(training_cost.size),
        "training_steps": np.arange(1, training_cost.size + 1).tolist(),
        "training_cost": training_cost.tolist(),
        "training_voltage_violation": training_voltage_violation.tolist(),
        "heldout": {
            "episode_count": int(summary["num_days"]),
            "economic_cost_mean_GBP": float(summary["mean_daily_cost"]),
            "economic_cost_by_episode_GBP": daily["daily_cost"].astype(float).tolist(),
            "voltage_violation_frequency": float(
                summary["voltage_step_violation_frequency"]
            ),
            "voltage_violation_magnitude_pu": float(
                normalized_voltage_magnitude
                * STANDALONE_VOLTAGE_NORMALISATION_PU
            ),
            "reported_normalized_voltage_violation_magnitude": (
                normalized_voltage_magnitude
            ),
            "end_state_violation_frequency": float(
                summary["end_state_violation_frequency"]
            ),
            "end_state_violation_magnitude": float(
                summary["end_state_violation_magnitude"]
            ),
        },
        "dispatch_path": str(dispatch_path.resolve()),
    }


def _sageflex_record(run_directory: Path) -> dict[str, Any]:
    metadata = _read_json(run_directory / "metadata.json")
    evaluation = _read_json(run_directory / "evaluation.json")
    dataset = _read_json(run_directory / "dataset.json")["dataset"]
    metric_records = [
        json.loads(line)
        for line in (run_directory / "metrics.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]
    train_records = [
        record for record in metric_records if record.get("kind") == "train"
    ]
    if not train_records:
        raise ValueError(f"SAGEflex run has no training records: {run_directory}")
    details = metadata["details"]
    aggregate = evaluation["aggregate"]
    per_seed = evaluation.get("per_seed")
    if not isinstance(per_seed, list) or len(per_seed) != 1:
        raise ValueError(
            "This comparison requires one deterministic evaluation seed so "
            "each of the 31 held-out days appears exactly once."
        )
    evaluation_mode = evaluation["protocol"].get("mode")
    if evaluation_mode != "chronological_carry":
        raise ValueError(
            "This comparison requires chronological_carry evaluation to match "
            "the standalone cross-day state transition."
        )
    episodes = per_seed[0]["episodes"]
    runtime = metadata["runtime"]

    return {
        "run_directory": str(run_directory.resolve()),
        "source_fingerprint": metadata["identity"]["source_fingerprint"],
        "dataset_content_digest": dataset["content_digest"],
        "compile_seconds": float(details["compile_seconds"]),
        "training_seconds": float(details["learner_seconds"]),
        "end_to_end_training_seconds": float(
            details["end_to_end_training_seconds"]
        ),
        "evaluation_seconds": float(evaluation["wall_time_seconds"]),
        "evaluation_seed": int(per_seed[0]["seed"]),
        "evaluation_mode": evaluation_mode,
        "training_updates": int(details["completed_updates"]),
        "training_steps": [int(record["step"]) for record in train_records],
        "training_cost": [
            float(record["metrics"]["cost"]) for record in train_records
        ],
        "training_voltage_violation": [
            float(record["metrics"]["vio_voltage"])
            for record in train_records
        ],
        "heldout": {
            "episode_count": int(aggregate["episode_count"]),
            "economic_cost_mean_GBP": float(aggregate["economic_cost_mean"]),
            "economic_cost_by_episode_GBP": [
                float(episode["economic_cost"]) for episode in episodes
            ],
            "voltage_violation_frequency": float(
                aggregate["global_constraints"]["voltage"]["frequency"]
            ),
            "voltage_violation_magnitude_pu": float(
                aggregate["global_constraints"]["voltage"][
                    "mean_episode_magnitude"
                ]
            ),
            "normalized_constraint_violation_mean": float(
                aggregate["normalized_constraint_violation_mean"]
            ),
            "network_failure_frequency": float(
                aggregate["solvers"]["network"]["failure_frequency"]
            ),
        },
        "runtime": {
            "python": runtime["python"],
            "jax": runtime["packages"]["jax"],
            "jaxlib": runtime["packages"]["jaxlib"],
            "backend": runtime["jax"]["backend"],
            "device": runtime["jax"]["devices"][0]["kind"],
            "enable_x64": bool(runtime["jax"]["enable_x64"]),
        },
    }


def _relative_difference(candidate: float, reference: float) -> float:
    return float((candidate - reference) / reference)


def _comparison_record(
    standalone: dict[str, Any],
    sageflex: dict[str, Any],
) -> dict[str, float]:
    standalone_cost = standalone["heldout"]["economic_cost_mean_GBP"]
    sageflex_cost = sageflex["heldout"]["economic_cost_mean_GBP"]
    return {
        "heldout_cost_relative_difference": _relative_difference(
            sageflex_cost, standalone_cost
        ),
        "heldout_voltage_frequency_difference": float(
            sageflex["heldout"]["voltage_violation_frequency"]
            - standalone["heldout"]["voltage_violation_frequency"]
        ),
        "heldout_voltage_magnitude_difference_pu": float(
            sageflex["heldout"]["voltage_violation_magnitude_pu"]
            - standalone["heldout"]["voltage_violation_magnitude_pu"]
        ),
        "training_time_ratio_sageflex_over_standalone": float(
            sageflex["training_seconds"] / standalone["training_seconds"]
        ),
        "compile_time_ratio_sageflex_over_standalone": float(
            sageflex["compile_seconds"] / standalone["compile_seconds"]
        ),
    }


def _independent_dispatch_evaluation(
    run_directory: Path,
    evaluation_seed: int,
) -> dict[str, Any]:
    matches = []
    for report_path in sorted((run_directory / "evaluations").glob("*.json")):
        evaluation = _read_json(report_path)
        protocol = evaluation.get("protocol", {})
        if (
            protocol.get("mode") == "independent"
            and protocol.get("deterministic") is True
            and protocol.get("evaluation_seeds") == [evaluation_seed]
        ):
            matches.append(evaluation)
    if len(matches) != 1:
        raise ValueError(
            "Dispatch comparison requires exactly one deterministic independent "
            f"report for seed {evaluation_seed}; found {len(matches)}."
        )
    return matches[0]


def _collect_sageflex_dispatch(
    run_directory: Path,
    *,
    evaluation_seed: int,
    episode_index: int,
) -> dict[str, np.ndarray]:
    """Replay one evaluated episode and return aggregate physical signals."""
    from sageflex.experiments.artifacts import (
        RunBundle,
        environment_metadata_document,
        file_sha256,
        load_policy_artifact,
    )
    from sageflex.experiments.dispatch import _selected_episode
    from sageflex.experiments.evaluation import (
        _resolve_config_path,
        _selected_policy_path,
        _verify_run_compatibility,
    )
    from sageflex.experiments.runtime import build_experiment
    from sageflex.utils.config_loader import load_config
    from sageflex.viz.rollouts import collect_policy_rollout

    bundle = RunBundle.open(run_directory)
    evaluation = _independent_dispatch_evaluation(
        bundle.path,
        evaluation_seed,
    )
    if evaluation.get("run_identity") != bundle.identity.to_document():
        raise ValueError("Evaluation report belongs to a different run.")
    if evaluation["protocol"].get("deterministic") is not True:
        raise ValueError("Dispatch comparison requires deterministic evaluation.")
    _, _, _ = _selected_episode(
        evaluation,
        evaluation_seed=evaluation_seed,
        episode_index=episode_index,
    )
    config_path = _resolve_config_path(bundle.path)
    config = load_config(str(config_path))
    dataset = _read_json(bundle.path / "dataset.json")["dataset"]

    with build_experiment(
        config,
        purpose="evaluation",
        config_path=config_path,
        data_path=dataset["local_path"],
        saved_split_episode_ids=dataset["split_episode_ids"],
    ) as runtime:
        _verify_run_compatibility(bundle, runtime)
        algorithm = runtime.resolved.algorithm_definition
        policy_path = _selected_policy_path(bundle.path)
        if evaluation["protocol"].get("selected_policy_sha256") != file_sha256(
            policy_path
        ):
            raise ValueError("Evaluation and selected policy artifacts differ.")
        stored_policy = load_policy_artifact(
            policy_path,
            expected_algorithm=algorithm.name,
            expected_environment_metadata=environment_metadata_document(
                runtime.environment_metadata
            ),
            decode_policy_config=algorithm.decode_policy_config,
        )
        policy = algorithm.load_policy(
            stored_policy.policy, runtime.environment_metadata
        )
        rollout = collect_policy_rollout(
            runtime.environment,
            policy,
            evaluation_seed=evaluation_seed,
            episode_index=episode_index,
            deterministic=True,
        )
        telemetry = rollout.telemetry
        device_power = np.asarray(
            telemetry["device_action_power_kW"], dtype=np.float64
        )
        device_types = np.asarray(
            getattr(runtime.environment, "device_types_list")
        )

        dispatch = {
            "battery_power_kW": device_power[:, device_types == "battery"].sum(
                axis=1
            ),
            "heat_pump_power_kW": device_power[
                :, device_types == "heat_pump"
            ].sum(axis=1),
            "generator_power_kW": device_power[:, device_types == "gen"].sum(
                axis=1
            ),
            "demand_power_kW": np.asarray(
                telemetry["demand_kW"], dtype=np.float64
            ).sum(axis=1),
            "solar_power_kW": np.asarray(
                telemetry["solar_kW"], dtype=np.float64
            ).sum(axis=1),
            "substation_power_kW": np.asarray(
                telemetry["substation_power_kW"], dtype=np.float64
            ),
            "voltage_min_pu": np.minimum.reduce(
                [
                    np.asarray(telemetry[f"v_min_{phase}_pu"], dtype=np.float64)
                    for phase in "ABC"
                ]
            ),
            "voltage_max_pu": np.maximum.reduce(
                [
                    np.asarray(telemetry[f"v_max_{phase}_pu"], dtype=np.float64)
                    for phase in "ABC"
                ]
            ),
        }
    return dispatch


def _standalone_dispatch(path: Path, episode_index: int) -> dict[str, np.ndarray]:
    def align_post_transition_network(values: np.ndarray) -> np.ndarray:
        """Align the standalone pre-transition network log with its actions."""
        aligned = np.full(values.shape, np.nan, dtype=np.float64)
        aligned[:-1] = values[1:]
        return aligned

    with np.load(path) as stored:
        agent_types = np.asarray(stored["agent_types"])
        actual_power = np.asarray(
            stored["actual_power"][episode_index], dtype=np.float64
        )
        voltage_min = np.minimum.reduce(
            [
                np.asarray(stored[f"v_min_{phase}_hist"][episode_index])
                for phase in "ABC"
            ]
        )
        voltage_max = np.maximum.reduce(
            [
                np.asarray(stored[f"v_max_{phase}_hist"][episode_index])
                for phase in "ABC"
            ]
        )
        return {
            "battery_power_kW": actual_power[:, agent_types == "battery"].sum(
                axis=1
            ),
            "heat_pump_power_kW": actual_power[
                :, agent_types == "heat_pump"
            ].sum(axis=1),
            "generator_power_kW": actual_power[:, agent_types == "gen"].sum(
                axis=1
            ),
            "demand_power_kW": np.asarray(
                stored["demand_hist"][episode_index], dtype=np.float64
            ).sum(axis=1),
            "solar_power_kW": np.asarray(
                stored["solar_hist"][episode_index], dtype=np.float64
            ).sum(axis=1),
            "substation_apparent_power_kVA": align_post_transition_network(
                np.asarray(
                    stored["substation_power_hist"][episode_index],
                    dtype=np.float64,
                )
            ),
            "voltage_min_pu": align_post_transition_network(voltage_min),
            "voltage_max_pu": align_post_transition_network(voltage_max),
        }


def _plot_learning(
    algorithms: dict[str, dict[str, Any]], output_path: Path
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex="row")
    for row, algorithm_name in enumerate(ALGORITHMS):
        comparison = algorithms[algorithm_name]
        for implementation, color in (("standalone", "#5E6B7C"), ("sageflex", "#00A6E8")):
            record = comparison[implementation]
            label = "Standalone" if implementation == "standalone" else "SAGEflex"
            axes[row, 0].plot(
                record["training_steps"],
                record["training_cost"],
                color=color,
                linewidth=1.7,
                label=label,
            )
            axes[row, 1].plot(
                record["training_steps"],
                record["training_voltage_violation"],
                color=color,
                linewidth=1.7,
                label=label,
            )
        axes[row, 0].set_ylabel(f"{algorithm_name.upper()}\ntraining cost (GBP)")
        axes[row, 1].set_ylabel("voltage violation")
        axes[row, 0].grid(alpha=0.25)
        axes[row, 1].grid(alpha=0.25)
    axes[0, 0].set_title("Fresh-rollout training cost")
    axes[0, 1].set_title("Fresh-rollout voltage violation")
    axes[-1, 0].set_xlabel("policy update")
    axes[-1, 1].set_xlabel("policy update")
    axes[0, 0].legend(frameon=False)
    axes[0, 1].legend(frameon=False)
    fig.suptitle("IEEE-123 · 1000 heterogeneous agents · seed 42")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_heldout(
    algorithms: dict[str, dict[str, Any]], output_path: Path
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    episode_numbers = np.arange(1, 32)
    colors = {"standalone": "#5E6B7C", "sageflex": "#00A6E8"}
    for row, algorithm_name in enumerate(ALGORITHMS):
        comparison = algorithms[algorithm_name]
        for implementation in ("standalone", "sageflex"):
            heldout = comparison[implementation]["heldout"]
            axes[row, 0].plot(
                episode_numbers,
                heldout["economic_cost_by_episode_GBP"],
                marker="o",
                markersize=2.5,
                linewidth=1.3,
                color=colors[implementation],
                label=(
                    "Standalone" if implementation == "standalone" else "SAGEflex"
                ),
            )
        labels = ("Standalone", "SAGEflex")
        frequencies = [
            comparison[implementation]["heldout"]["voltage_violation_frequency"]
            for implementation in ("standalone", "sageflex")
        ]
        magnitudes = [
            comparison[implementation]["heldout"][
                "voltage_violation_magnitude_pu"
            ]
            for implementation in ("standalone", "sageflex")
        ]
        x_positions = np.arange(2)
        axes[row, 1].bar(
            x_positions - 0.18,
            frequencies,
            width=0.36,
            label="step frequency",
            color="#7C3AED",
        )
        axes[row, 1].bar(
            x_positions + 0.18,
            magnitudes,
            width=0.36,
            label="mean episode magnitude (p.u.)",
            color="#22C55E",
        )
        axes[row, 1].set_xticks(x_positions, labels)
        axes[row, 0].set_ylabel(f"{algorithm_name.upper()}\ndaily cost (GBP)")
        axes[row, 1].set_ylabel("violation metric")
        axes[row, 0].grid(alpha=0.25)
        axes[row, 1].grid(axis="y", alpha=0.25)
    axes[0, 0].set_title("Complete 31-day held-out cost")
    axes[0, 1].set_title("Held-out voltage behavior")
    axes[-1, 0].set_xlabel("chronological test day")
    axes[0, 0].legend(frameon=False)
    axes[0, 1].legend(frameon=False, fontsize=9)
    fig.suptitle(
        "Deterministic selected-policy evaluation · chronological state carry"
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_dispatch(
    standalone: dict[str, np.ndarray],
    sageflex: dict[str, np.ndarray],
    output_path: Path,
) -> None:
    dispatches = (("Standalone GradMAP", standalone), ("SAGEflex GradMAP", sageflex))
    fig, axes = plt.subplots(3, 2, figsize=(13, 8), sharex=True)
    hours = np.arange(standalone["substation_apparent_power_kVA"].size) * 0.25
    for column, (title, dispatch) in enumerate(dispatches):
        axes[0, column].plot(hours, dispatch["demand_power_kW"], label="demand")
        axes[0, column].plot(hours, dispatch["solar_power_kW"], label="solar")
        axes[0, column].plot(
            hours, dispatch["battery_power_kW"], label="battery"
        )
        axes[0, column].plot(
            hours, dispatch["heat_pump_power_kW"], label="heat pump"
        )
        axes[0, column].plot(
            hours, dispatch["generator_power_kW"], label="generator"
        )
        axes[0, column].set_title(title)
        axes[0, column].set_ylabel("aggregate power (kW)")
        if column == 0:
            network_power = dispatch["substation_apparent_power_kVA"]
            network_label = "substation apparent-power sum"
            network_unit = "substation apparent power (kVA)"
        else:
            network_power = dispatch["substation_power_kW"]
            network_label = "signed substation active power"
            network_unit = "substation active power (kW)"
        axes[1, column].plot(
            hours,
            network_power,
            color="#0B1D36",
            label=network_label,
        )
        axes[1, column].axhline(0.0, color="#5E6B7C", linewidth=0.8)
        axes[1, column].set_ylabel(network_unit)
        axes[2, column].fill_between(
            hours,
            dispatch["voltage_min_pu"],
            dispatch["voltage_max_pu"],
            color="#00B2FF",
            alpha=0.28,
            label="three-phase feeder envelope",
        )
        axes[2, column].axhline(0.95, color="#DC2626", linestyle="--")
        axes[2, column].axhline(1.05, color="#DC2626", linestyle="--")
        axes[2, column].set_ylabel("voltage (p.u.)")
        axes[2, column].set_xlabel("hour")
        for axis in axes[:, column]:
            axis.grid(alpha=0.22)
            axis.legend(frameon=False, fontsize=8, ncol=2)
    for row in (0, 2):
        lower = min(axes[row, 0].get_ylim()[0], axes[row, 1].get_ylim()[0])
        upper = max(axes[row, 0].get_ylim()[1], axes[row, 1].get_ylim()[1])
        axes[row, 0].set_ylim(lower, upper)
        axes[row, 1].set_ylim(lower, upper)
    fig.suptitle("First chronological IEEE-123 test day · deterministic GradMAP dispatch")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _validate_report(output_directory: Path) -> dict[str, Any]:
    report_path = output_directory / "comparison.json"
    report = _read_json(report_path)
    if report.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Unsupported comparison schema in {report_path}.")
    algorithms = report.get("algorithms")
    if not isinstance(algorithms, dict) or set(algorithms) != set(ALGORITHMS):
        raise ValueError("Comparison report must contain GradMA and GradMAP.")
    protocol = report.get("protocol")
    if not isinstance(protocol, dict):
        raise ValueError("Comparison report is missing its protocol.")
    expected_state_protocol = {
        "standalone": "nominal initial state, then chronological carry",
        "sageflex": "seeded initial reset, then chronological carry",
    }
    if protocol.get("heldout_state_protocol") != expected_state_protocol:
        raise ValueError("Comparison report has the wrong held-out state protocol.")
    for algorithm_name in ALGORITHMS:
        comparison = algorithms[algorithm_name]
        for implementation in ("standalone", "sageflex"):
            record = comparison[implementation]
            numeric_fields = (
                record["compile_seconds"],
                record["training_seconds"],
                record["heldout"]["economic_cost_mean_GBP"],
                record["heldout"]["voltage_violation_frequency"],
                record["heldout"]["voltage_violation_magnitude_pu"],
            )
            if not np.all(np.isfinite(numeric_fields)):
                raise ValueError(
                    f"{algorithm_name}/{implementation} has non-finite metrics."
                )
            if record["heldout"]["episode_count"] != 31:
                raise ValueError(
                    f"{algorithm_name}/{implementation} did not evaluate 31 days."
                )
        standalone = comparison["standalone"]
        converted_voltage_magnitude = (
            standalone["heldout"][
                "reported_normalized_voltage_violation_magnitude"
            ]
            * STANDALONE_VOLTAGE_NORMALISATION_PU
        )
        if not np.isclose(
            converted_voltage_magnitude,
            standalone["heldout"]["voltage_violation_magnitude_pu"],
        ):
            raise ValueError(
                f"{algorithm_name} standalone voltage units were not converted."
            )
        if comparison["sageflex"].get("evaluation_mode") != "chronological_carry":
            raise ValueError(
                f"{algorithm_name} SAGEflex evaluation did not carry state."
            )
    missing_figures = [
        filename
        for filename in FIGURE_FILENAMES
        if not (output_directory / filename).is_file()
    ]
    if missing_figures:
        raise FileNotFoundError(f"Missing comparison figures: {missing_figures}")
    return report


def generate_comparison(arguments: argparse.Namespace) -> Path:
    output_directory = arguments.output_directory.resolve()
    output_directory.mkdir(parents=True, exist_ok=True)
    standalone_roots = {
        "gradmap": arguments.reference_gradmap.resolve(),
        "gradma": arguments.reference_gradma.resolve(),
    }
    sageflex_roots = {
        "gradmap": arguments.sageflex_gradmap.resolve(),
        "gradma": arguments.sageflex_gradma.resolve(),
    }
    standalone_compile_seconds = {
        "gradmap": arguments.reference_gradmap_compile_seconds,
        "gradma": arguments.reference_gradma_compile_seconds,
    }

    algorithms: dict[str, dict[str, Any]] = {}
    for algorithm_name in ALGORITHMS:
        standalone = _standalone_record(
            standalone_roots[algorithm_name],
            compile_seconds=standalone_compile_seconds[algorithm_name],
        )
        sageflex = _sageflex_record(sageflex_roots[algorithm_name])
        algorithms[algorithm_name] = {
            "standalone": standalone,
            "sageflex": sageflex,
            "comparison": _comparison_record(standalone, sageflex),
        }
    dataset_digests = {
        algorithms[algorithm_name]["sageflex"]["dataset_content_digest"]
        for algorithm_name in ALGORITHMS
    }
    if len(dataset_digests) != 1:
        raise ValueError("GradMA and GradMAP did not use the same SAGEflex dataset.")
    evaluation_seeds = {
        algorithms[algorithm_name]["sageflex"]["evaluation_seed"]
        for algorithm_name in ALGORITHMS
    }
    if evaluation_seeds != {arguments.evaluation_seed}:
        raise ValueError(
            "SAGEflex evaluations do not use the requested comparison seed."
        )

    report = {
        "schema_version": SCHEMA_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "network": "IEEE-123",
            "num_agents": 1000,
            "fleet": {"battery": 334, "heat_pump": 333, "generator": 333},
            "training_seed": 42,
            "evaluation_seed": arguments.evaluation_seed,
            "episode_steps": 96,
            "timestep_minutes": 15,
            "parallel_environments": 500,
            "training_episode_order": {
                "standalone": "replacement sampling",
                "sageflex": "seeded complete-episode permutation with repeat",
            },
            "test_split": "final 31 of 396 chronological days",
            "heldout_state_protocol": {
                "standalone": "nominal initial state, then chronological carry",
                "sageflex": "seeded initial reset, then chronological carry",
            },
            "dispatch_protocol": (
                "first chronological test day from separate deterministic "
                "independent evaluations"
            ),
            "voltage_magnitude_metric": (
                "mean per-episode cumulative raw voltage margin in p.u.; the "
                "standalone reported value is multiplied by 0.05*96=4.8"
            ),
            "sageflex_dataset_content_digest": next(iter(dataset_digests)),
        },
        "hardware": algorithms["gradmap"]["sageflex"]["runtime"],
        "standalone_software": {
            "python": arguments.reference_python_version,
            "jax": arguments.reference_jax_version,
            "jaxlib": arguments.reference_jaxlib_version,
            "source_commit": arguments.reference_source_commit,
            "source_worktree_diff_sha256": (
                arguments.reference_source_diff_sha256
            ),
        },
        "algorithms": algorithms,
        "interpretation": [
            "This is a one-training-seed implementation comparison, not a statistical algorithm benchmark.",
            "Held-out days, physical profiles, and chronological carry match; the first-day initial-state rules and training episode-order contracts intentionally differ.",
            "GPU arithmetic is not expected to be bitwise deterministic across implementations or JAX versions.",
            "Standalone evaluation time is not included in its training-only timer; SAGEflex reports evaluation separately.",
            "The standalone dispatch archive logs network state before each transition; the dispatch figure shifts those network fields forward by one interval and leaves its unavailable final interval blank.",
            "Standalone dispatch exposes summed phase apparent-power magnitudes in kVA; SAGEflex exposes signed active power in kW, so those panels use separate units and scales.",
            "The representative dispatch uses separate independent reports; only the 31-day held-out metrics use chronological carry.",
        ],
    }
    report_path = output_directory / "comparison.json"
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    _plot_learning(algorithms, output_directory / FIGURE_FILENAMES[0])
    _plot_heldout(algorithms, output_directory / FIGURE_FILENAMES[1])
    standalone_dispatch = _standalone_dispatch(
        Path(algorithms["gradmap"]["standalone"]["dispatch_path"]),
        arguments.episode_index,
    )
    sageflex_dispatch = _collect_sageflex_dispatch(
        sageflex_roots["gradmap"],
        evaluation_seed=arguments.evaluation_seed,
        episode_index=arguments.episode_index,
    )
    _plot_dispatch(
        standalone_dispatch,
        sageflex_dispatch,
        output_directory / FIGURE_FILENAMES[2],
    )
    _validate_report(output_directory)
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare standalone and SAGEflex IEEE-123 GradMA runs."
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=Path(__file__).with_name("results"),
    )
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--reference-gradmap", type=Path)
    parser.add_argument("--reference-gradma", type=Path)
    parser.add_argument("--sageflex-gradmap", type=Path)
    parser.add_argument("--sageflex-gradma", type=Path)
    parser.add_argument("--reference-gradmap-compile-seconds", type=float)
    parser.add_argument("--reference-gradma-compile-seconds", type=float)
    parser.add_argument("--reference-python-version", default="3.10.19")
    parser.add_argument("--reference-jax-version", default="0.4.38")
    parser.add_argument("--reference-jaxlib-version", default="0.4.38")
    parser.add_argument("--reference-source-commit")
    parser.add_argument("--reference-source-diff-sha256")
    parser.add_argument("--evaluation-seed", type=int, default=42 + 12345)
    parser.add_argument("--episode-index", type=int, default=0)
    arguments = parser.parse_args()

    if arguments.check_only:
        report = _validate_report(arguments.output_directory.resolve())
        print(
            "IEEE-123 comparison valid | "
            f"algorithms={','.join(sorted(report['algorithms']))} | "
            "heldout_days=31"
        )
        return

    required = {
        "--reference-gradmap": arguments.reference_gradmap,
        "--reference-gradma": arguments.reference_gradma,
        "--sageflex-gradmap": arguments.sageflex_gradmap,
        "--sageflex-gradma": arguments.sageflex_gradma,
        "--reference-gradmap-compile-seconds": (
            arguments.reference_gradmap_compile_seconds
        ),
        "--reference-gradma-compile-seconds": (
            arguments.reference_gradma_compile_seconds
        ),
        "--reference-source-commit": arguments.reference_source_commit,
        "--reference-source-diff-sha256": (
            arguments.reference_source_diff_sha256
        ),
    }
    missing = [name for name, argument in required.items() if argument is None]
    if missing:
        parser.error("generation requires " + ", ".join(missing))
    report_path = generate_comparison(arguments)
    print(f"Comparison report: {report_path}")


if __name__ == "__main__":
    main()
