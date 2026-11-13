#!/usr/bin/env python3
"""Export one completed science sweep as strict, seed-level JSON evidence."""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median, pstdev
import subprocess
from typing import Any

import jsonschema

from sageflex.algorithm_tools.artifacts import (
    CORE_NUMERICAL_PACKAGES,
    REFERENCE_REPLAY_CLEAR_ENV_VARS,
    RunBundle,
    _identity_config_document,
    file_sha256,
    fingerprint_json,
    resolve_run_artifact,
    write_json_document,
)


SCHEMA_VERSION = "sageflex-science-baseline-0.1"
EXPECTED_TRAIN_SEEDS = (3, 7, 11)
KPI_DENOMINATOR_POLICY = (
    "Only active transitions enter cost and solver denominators; constraint "
    "denominators include only entries explicitly marked applicable by the "
    "environment."
)
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = Path(__file__).with_name("science_baseline.schema.json")
ENVIRONMENT_CLASS_IDENTITIES = {
    "hems": "sageflex.envs.hems:HEMS",
    "distnet": "sageflex.envs.distnet_env:DistNetEnv",
    "trans_distnet": "sageflex.envs.trans_distnet_env:TransDistNetEnv",
}


@dataclass(frozen=True, slots=True)
class BaselineDefinition:
    """Static intent that a completed sweep bundle must match exactly."""

    baseline_id: str
    environment_id: str
    algorithm: str
    config_path: str
    sweep_path: str
    learning_rate: float
    differentiability_status: str
    differentiability_certificate: str
    differentiability_note: str


BASELINES = {
    "hems-ippo-pilot-v1": BaselineDefinition(
        baseline_id="hems-ippo-pilot-v1",
        environment_id="hems",
        algorithm="ippo",
        config_path="conf/baselines/hems/ippo_pilot.py",
        sweep_path="conf/sweeps/baselines/hems/ippo_pilot.py",
        learning_rate=3e-4,
        differentiability_status="certified_fixture_only",
        differentiability_certificate="hems-copper-plate/action-v2",
        differentiability_note=(
            "HEMS derivatives are certified only on the dedicated fixture; "
            "this practical-pilot RL fleet does not extend that boundary."
        ),
    ),
    "distnet-prdl-mappo-pilot-v2": BaselineDefinition(
        baseline_id="distnet-prdl-mappo-pilot-v2",
        environment_id="distnet",
        algorithm="prdl-mappo",
        config_path="conf/baselines/distnet/prdl_mappo_pilot.py",
        sweep_path="conf/sweeps/baselines/distnet/prdl_mappo_pilot.py",
        learning_rate=5e-4,
        differentiability_status="pending",
        differentiability_certificate="DistNet-v0/pending",
        differentiability_note="DistNet differentiability has not been certified.",
    ),
    "trans-distnet-prdl-mappo-pilot-v2": BaselineDefinition(
        baseline_id="trans-distnet-prdl-mappo-pilot-v2",
        environment_id="trans_distnet",
        algorithm="prdl-mappo",
        config_path="conf/baselines/trans_distnet/prdl_mappo_pilot.py",
        sweep_path="conf/sweeps/baselines/trans_distnet/prdl_mappo_pilot.py",
        learning_rate=1e-3,
        differentiability_status="pending",
        differentiability_certificate="TransDistNet-v0/pending",
        differentiability_note=(
            "TransDistNet differentiability has not been certified."
        ),
    ),
}


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Non-finite JSON constant is forbidden: {value}.")


def _read_object(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required science artifact is missing: {path}")
    try:
        document = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=_reject_json_constant,
        )
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON artifact: {path}") from error
    if not isinstance(document, dict):
        raise ValueError(f"Science artifacts must be JSON objects: {path}")
    _require_finite(document, str(path))
    return document


def _read_jsonl(path: Path) -> tuple[dict[str, Any], ...]:
    if not path.is_file():
        raise FileNotFoundError(f"Required science journal is missing: {path}")
    payload = path.read_bytes()
    if not payload or not payload.endswith(b"\n"):
        raise ValueError(f"Science journal must end with a complete record: {path}")
    records = []
    for line_number, line in enumerate(payload.splitlines(), start=1):
        try:
            record = json.loads(line, parse_constant=_reject_json_constant)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError(
                f"Invalid JSONL record {line_number} in {path}."
            ) from error
        if not isinstance(record, dict):
            raise ValueError(f"JSONL record {line_number} in {path} is not an object.")
        _require_finite(record, f"{path}:{line_number}")
        records.append(record)
    return tuple(records)


def _require_finite(value: Any, location: str) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"Non-finite numeric value in {location}.")
    if isinstance(value, dict):
        for name, child in value.items():
            _require_finite(child, f"{location}.{name}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _require_finite(child, f"{location}[{index}]")


def _require_equal(actual: Any, expected: Any, label: str) -> None:
    if actual != expected:
        raise ValueError(f"{label} mismatch: expected {expected!r}, got {actual!r}.")


def _require_tracking_disabled(config: dict[str, Any], label: str) -> None:
    """Reject any science run that could have contacted an external tracker."""
    _require_equal(config.get("tracking_mode"), "disabled", f"{label} tracking mode")
    _require_equal(config.get("tracking_entity"), None, f"{label} tracking entity")


def _require_sha256(value: Any, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest.")
    return value


def _require_git_source(source: dict[str, Any], label: str) -> dict[str, Any]:
    _require_equal(source.get("kind"), "git_checkout", f"{label} source kind")
    commit = source.get("commit")
    if (
        not isinstance(commit, str)
        or len(commit) != 40
        or any(character not in "0123456789abcdef" for character in commit)
    ):
        raise ValueError(f"{label} commit must be a lowercase Git SHA-1.")
    dirty = source.get("dirty")
    if type(dirty) is not bool:
        raise ValueError(f"{label} dirty flag must be Boolean.")
    if dirty:
        raise ValueError(f"{label} source must come from a clean Git checkout.")
    patch = source.get("tracked_patch_sha256")
    if patch is not None:
        raise ValueError(f"{label} clean source cannot contain a tracked patch.")
    _require_equal(source.get("package_version"), None, f"{label} package version")
    _require_equal(source.get("package_digest"), None, f"{label} package digest")
    _require_equal(source.get("reconstructable"), True, f"{label} reconstructable")
    _require_equal(
        source.get("non_reconstructable_reasons"),
        [],
        f"{label} reconstruction failures",
    )
    if not isinstance(source.get("callables"), list) or not isinstance(
        source.get("captured_files"), dict
    ):
        raise ValueError(f"{label} source has incomplete reconstruction evidence.")
    return {"commit": commit, "dirty": dirty, "tracked_patch_sha256": patch}


def _require_repository_revision(commit: str) -> str:
    """Bind evidence to the clean checkout and lockfile used for export."""
    head = _git_checkout_bytes("rev-parse", "HEAD").decode("ascii").strip()
    _require_equal(head, commit, "export checkout commit")
    if _git_checkout_bytes("status", "--porcelain", "--untracked-files=all"):
        raise ValueError("Science export requires a clean current checkout.")
    committed_lock = _git_checkout_bytes("show", f"{commit}:uv.lock")
    if not committed_lock:
        raise ValueError("The evidence commit contains no uv.lock payload.")
    return hashlib.sha256(committed_lock).hexdigest()


def _git_checkout_bytes(*arguments: str) -> bytes:
    """Run one read-only Git query against the evidence checkout."""
    result = subprocess.run(
        ["git", *arguments],
        cwd=REPOSITORY_ROOT,
        check=False,
        capture_output=True,
    )
    if result.returncode != 0:
        raise ValueError("Science export requires an available local Git checkout.")
    return result.stdout


def _seedless_scientific_config(
    config: dict[str, Any],
    *,
    training_seed: int,
) -> dict[str, Any]:
    scientific = _identity_config_document(config)
    _require_equal(scientific.pop("seed", None), training_seed, "training seed")
    return scientific


def _config_fingerprints(
    config: dict[str, Any],
    *,
    training_seed: int,
) -> tuple[str, str]:
    scientific = _seedless_scientific_config(
        config,
        training_seed=training_seed,
    )
    candidate = fingerprint_json(scientific)
    base = deepcopy(scientific)
    if "learning_rate" not in base:
        raise ValueError("Science config has no swept learning_rate field.")
    del base["learning_rate"]
    return candidate, fingerprint_json(base)


def _validate_sweep_intent(
    definition: BaselineDefinition,
    sweep: dict[str, Any],
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    from sageflex.algorithm_tools.provenance import resolved_config_document
    from sageflex.algorithm_tools.configuration import load_config

    config_path = REPOSITORY_ROOT / definition.config_path
    loaded_config = load_config(str(config_path))
    constraint_mode = loaded_config.constraint_mode
    validation_objective = (
        "validation/episode_return_mean"
        if constraint_mode == "soft"
        else "validation/economic_cost_mean"
    )
    direction = "maximize" if constraint_mode == "soft" else "minimize"
    config_digest = hashlib.sha256(config_path.read_bytes()).hexdigest()
    _require_equal(
        sweep.get("base_config_sha256"),
        config_digest,
        "baseline config digest",
    )
    spec = sweep.get("spec")
    if not isinstance(spec, dict):
        raise ValueError("sweep.json has no spec object.")
    base_parts = Path(str(spec.get("base_config_path"))).parts
    expected_parts = Path(definition.config_path).parts
    if base_parts[-len(expected_parts) :] != expected_parts:
        raise ValueError(
            "Sweep base config path does not match the baseline definition."
        )
    expected_spec = {
        "train_seeds": list(EXPECTED_TRAIN_SEEDS),
        "constraint_mode": constraint_mode,
        "feasibility_tolerance": loaded_config.feasibility_tolerance,
        "validation_objective": validation_objective,
        "seed_aggregation": "mean",
        "direction": direction,
        "candidate_count": 1,
        "sampler_seed": 20260801,
        "execution": "sequential",
        "gpu_devices": [],
        "compilation_signature": None,
        "final_fit_data": "train_only",
        "tie_break": "candidate_id",
        "parameters": {
            "algorithm.learning_rate": {
                "type": "grid",
                "values": [definition.learning_rate],
            }
        },
    }
    for name, expected in expected_spec.items():
        _require_equal(spec.get(name), expected, f"sweep spec {name}")

    context = sweep.get("context_identity")
    if not isinstance(context, dict):
        raise ValueError("sweep.json has no context_identity object.")
    parent_lock = context.get("parent_lock")
    if not isinstance(parent_lock, dict):
        raise ValueError("Sweep context has no parent lock.")
    base_config = parent_lock.get("base_resolved_config")
    if not isinstance(base_config, dict):
        raise ValueError("Sweep parent lock has no resolved base config.")
    loaded_base = resolved_config_document(loaded_config)
    _require_tracking_disabled(loaded_base, "base config")
    expected_base = _seedless_scientific_config(loaded_base, training_seed=3)
    del expected_base["learning_rate"]
    _require_equal(base_config, expected_base, "full base scientific config")
    _require_equal(
        parent_lock.get("base_resolved_config_fingerprint"),
        fingerprint_json(expected_base),
        "base scientific config fingerprint",
    )
    for name, expected in {
        "algorithm": definition.algorithm,
        "training_episode_order_seed": 20260801,
        "validation_fraction": 0.25,
        "test_fraction": 0.25,
    }.items():
        _require_equal(base_config.get(name), expected, f"base config {name}")
    _require_equal(
        base_config.get("environment"),
        {"callable": ENVIRONMENT_CLASS_IDENTITIES[definition.environment_id]},
        "base config environment",
    )
    source = context.get("source")
    if not isinstance(source, dict):
        raise ValueError("Sweep context has no source provenance.")
    sweep_id = _require_sha256(sweep.get("sweep_id"), "sweep ID")
    _require_equal(
        sweep_id,
        fingerprint_json(
            {
                "format_version": sweep.get("format_version"),
                "base_config_sha256": sweep.get("base_config_sha256"),
                "spec": spec,
                "context_identity": context,
            }
        ),
        "sweep identity",
    )
    return sweep_id, parent_lock, _require_git_source(source, "sweep")


def _validate_selection(
    bundle: Path,
    sweep_id: str,
    dataset_fingerprint: str,
    learning_rate: float,
    constraint_mode: str,
    feasibility_tolerance: float | None,
) -> tuple[str, dict[str, Any], list[dict[str, Any]]]:
    from sageflex.algorithm_tools.artifacts import read_metrics
    from sageflex.evaluation.validation import (
        selection_from_records,
        validation_records_for_step,
    )

    selection = _read_object(bundle / "selection.json")
    _require_equal(selection.get("sweep_id"), sweep_id, "selection sweep ID")
    _require_equal(selection.get("locked"), True, "selection lock")
    _require_equal(selection.get("final_status"), "completed", "final status")
    _require_equal(selection.get("final_error"), None, "final error")
    _require_equal(
        selection.get("successful_seeds"),
        list(EXPECTED_TRAIN_SEEDS),
        "selection successful seeds",
    )
    _require_equal(
        selection.get("dataset_fingerprint"),
        dataset_fingerprint,
        "selection dataset fingerprint",
    )
    validation_objective = (
        "validation/episode_return_mean"
        if constraint_mode == "soft"
        else "validation/economic_cost_mean"
    )
    direction = "maximize" if constraint_mode == "soft" else "minimize"
    _require_equal(
        selection.get("validation_objective"),
        validation_objective,
        "selection objective",
    )
    _require_equal(selection.get("direction"), direction, "selection direction")
    _require_equal(
        selection.get("constraint_mode"),
        constraint_mode,
        "selection constraint mode",
    )
    _require_equal(
        selection.get("feasibility_tolerance"),
        feasibility_tolerance,
        "selection feasibility tolerance",
    )
    overrides = {"algorithm.learning_rate": learning_rate}
    _require_equal(selection.get("overrides"), overrides, "selected overrides")
    candidate_id = selection.get("candidate_id")
    if not isinstance(candidate_id, str) or not candidate_id:
        raise ValueError("selection.json has no candidate ID.")

    candidates = _read_jsonl(bundle / "candidates.jsonl")
    if len(candidates) != 1:
        raise ValueError("A science baseline requires exactly one candidate record.")
    candidate = candidates[0]
    for name, expected in {
        "sweep_id": sweep_id,
        "candidate_id": candidate_id,
        "status": "eligible",
        "selected": True,
        "successful_seeds": list(EXPECTED_TRAIN_SEEDS),
        "overrides": overrides,
        "validation_objective": validation_objective,
    }.items():
        _require_equal(candidate.get(name), expected, f"candidate {name}")

    children = _read_jsonl(bundle / "child_runs.jsonl")
    if len(children) != len(EXPECTED_TRAIN_SEEDS):
        raise ValueError("A science baseline requires exactly three child runs.")
    _require_equal(
        sorted(record.get("seed") for record in children),
        list(EXPECTED_TRAIN_SEEDS),
        "child training seeds",
    )
    child_runtimes: list[dict[str, Any]] = []
    for record in children:
        for name, expected in {
            "sweep_id": sweep_id,
            "candidate_id": candidate_id,
            "status": "completed",
            "dataset_fingerprint": dataset_fingerprint,
            "validation_objective": validation_objective,
            "constraint_mode": constraint_mode,
            "feasibility_tolerance": feasibility_tolerance,
        }.items():
            _require_equal(record.get(name), expected, f"child {name}")
        run_directory = Path(str(record.get("run_directory"))).resolve()
        try:
            run_directory.relative_to((bundle / "runs").resolve())
        except ValueError as error:
            raise ValueError(
                "Child run resolves outside the sweep runs directory."
            ) from error
        child_selection = _read_object(run_directory / "selection.json")
        metric_records = validation_records_for_step(
            read_metrics(run_directory / "metrics.jsonl"),
            child_selection["step"],
            constraint_mode,
            tuple(child_selection["validation_seeds"]),
        )
        selected = selection_from_records(
            metric_records,
            constraint_mode,
            feasibility_tolerance,
        )
        score = (
            selected.episode_return_mean
            if constraint_mode == "soft"
            else selected.economic_cost_mean
        )
        _require_equal(
            child_selection["score"], score, "validation metric record score"
        )
        _require_equal(record["validation_value"], score, "child validation score")
        _require_equal(
            record["normalized_constraint_violation"],
            selected.normalized_constraint_violation,
            "child violation",
        )
        resolved = _read_object(run_directory / "resolved_config.json").get("config")
        if not isinstance(resolved, dict):
            raise ValueError("Selection child has no resolved config object.")
        _require_tracking_disabled(resolved, "selection child")
        child_runtimes.append(
            _runtime_identity(_read_object(run_directory / "metadata.json"))
        )

    validation_mean = mean(float(record["validation_value"]) for record in children)
    compilation_signatures = sorted(
        {record["compilation_signature"] for record in children}
    )
    config_fingerprints = sorted({record["config_fingerprint"] for record in children})
    candidate_config_fingerprints = {
        record["candidate_config_fingerprint"] for record in children
    }
    base_config_fingerprints = {
        record["base_config_fingerprint"] for record in children
    }
    if len(compilation_signatures) != 1:
        raise ValueError("Science child runs have mixed compilation signatures.")
    if len(candidate_config_fingerprints) != 1 or len(base_config_fingerprints) != 1:
        raise ValueError("Science child runs have mixed scientific configs.")
    candidate_config_fingerprint = next(iter(candidate_config_fingerprints))
    base_config_fingerprint = next(iter(base_config_fingerprints))
    for artifact, label in ((candidate, "candidate"), (selection, "selection")):
        for name, expected in {
            "aggregate_validation_value": validation_mean,
            "seed_aggregation": "mean",
            "compilation_signatures": compilation_signatures,
            "config_fingerprints": config_fingerprints,
            "candidate_config_fingerprint": candidate_config_fingerprint,
            "base_config_fingerprint": base_config_fingerprint,
        }.items():
            _require_equal(artifact.get(name), expected, f"{label} {name}")
    return candidate_id, selection, child_runtimes


def _network_kpis(
    aggregate: dict[str, Any],
    label: str,
    *,
    magnitude_name: str = "mean_episode_magnitude",
) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        global_constraints = aggregate["global_constraints"]
        solvers = aggregate["solvers"]
        solver = solvers["network"]
    except (KeyError, TypeError) as error:
        raise ValueError(f"{label} has no constraint/solver KPIs.") from error
    network_failure = global_constraints.get("network_failure")
    if (
        not isinstance(global_constraints, dict)
        or not isinstance(solvers, dict)
        or not all(isinstance(value, dict) for value in solvers.values())
    ):
        raise ValueError(f"{label} has invalid constraint/solver KPIs.")
    if network_failure is not None:
        if not isinstance(network_failure, dict):
            raise ValueError(f"{label} has an invalid legacy network-failure KPI.")
        for name in ("violation_events", "frequency", magnitude_name):
            if network_failure.get(name) != 0:
                raise ValueError(f"{label} contains a network failure ({name}).")
    for solver_name, solver_values in solvers.items():
        for name in (
            "failure_count",
            "failure_frequency",
            "nonfinite_residual_count",
        ):
            if solver_values.get(name) != 0:
                raise ValueError(
                    f"{label} contains a {solver_name} solver failure ({name})."
                )
    return (
        {} if network_failure is None else dict(network_failure),
        dict(solver),
    )


def _validate_all_network_records(evaluation: dict[str, Any], label: str) -> None:
    aggregate = evaluation.get("aggregate")
    if not isinstance(aggregate, dict):
        raise ValueError(f"{label} has no aggregate object.")
    _network_kpis(aggregate, f"{label} aggregate")
    per_seed = evaluation.get("per_seed")
    if not isinstance(per_seed, list) or not per_seed:
        raise ValueError(f"{label} has no per-seed evaluation records.")
    for seed_index, seed_record in enumerate(per_seed):
        if not isinstance(seed_record, dict):
            raise ValueError(f"{label} per_seed[{seed_index}] is not an object.")
        seed_aggregate = seed_record.get("aggregate")
        if not isinstance(seed_aggregate, dict):
            raise ValueError(f"{label} per_seed[{seed_index}] has no aggregate.")
        _network_kpis(seed_aggregate, f"{label} per_seed[{seed_index}]")
        episodes = seed_record.get("episodes")
        if not isinstance(episodes, list) or not episodes:
            raise ValueError(f"{label} per_seed[{seed_index}] has no episodes.")
        for episode_index, episode in enumerate(episodes):
            if not isinstance(episode, dict):
                raise ValueError(
                    f"{label} per_seed[{seed_index}].episodes[{episode_index}] "
                    "is not an object."
                )
            _network_kpis(
                episode,
                f"{label} per_seed[{seed_index}].episodes[{episode_index}]",
                magnitude_name="cumulative_magnitude",
            )


def _require_numeric_tree(actual: Any, expected: Any, label: str) -> None:
    """Compare JSON metric trees with only a tiny float-rounding tolerance."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            raise ValueError(f"{label} metric fields mismatch.")
        for name, value in expected.items():
            _require_numeric_tree(actual[name], value, f"{label}.{name}")
        return
    if type(expected) is float:
        if type(actual) not in {int, float} or not math.isclose(
            float(actual), expected, rel_tol=0.0, abs_tol=1e-12
        ):
            raise ValueError(f"{label} metric value mismatch.")
        return
    _require_equal(actual, expected, label)


def _constraint_aggregate(
    episodes: list[dict[str, Any]],
    category: str,
) -> dict[str, dict[str, Any]]:
    names = tuple(episodes[0][category])
    if any(tuple(episode.get(category, {})) != names for episode in episodes):
        raise ValueError(f"Evaluation {category} names changed between episodes.")
    aggregate = {}
    for name in names:
        values = [episode[category][name] for episode in episodes]
        violations = sum(value["violation_events"] for value in values)
        applicable = sum(value["applicable_events"] for value in values)
        magnitudes = [
            value["cumulative_magnitude"]
            for value in values
            if value["applicable_events"] > 0
        ]
        aggregate[name] = {
            "violation_events": violations,
            "applicable_events": applicable,
            "frequency": violations / applicable if applicable else 0.0,
            "mean_episode_magnitude": mean(magnitudes) if magnitudes else 0.0,
        }
    return aggregate


def _solver_aggregate(episodes: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    names = tuple(episodes[0]["solvers"])
    if any(tuple(episode.get("solvers", {})) != names for episode in episodes):
        raise ValueError("Evaluation solver names changed between episodes.")
    aggregate = {}
    for name in names:
        values = [episode["solvers"][name] for episode in episodes]
        observations = sum(value["observation_count"] for value in values)
        failures = sum(value["failure_count"] for value in values)
        finite_count = sum(value["finite_residual_count"] for value in values)
        nonfinite_count = sum(value["nonfinite_residual_count"] for value in values)
        residual_sum = sum(
            (value["residual_mean"] or 0.0) * value["finite_residual_count"]
            for value in values
        )
        residual_maxima = [
            value["residual_max"]
            for value in values
            if value["residual_max"] is not None
        ]
        aggregate[name] = {
            "observation_count": observations,
            "failure_count": failures,
            "failure_frequency": failures / observations if observations else 0.0,
            "finite_residual_count": finite_count,
            "nonfinite_residual_count": nonfinite_count,
            "residual_mean": residual_sum / finite_count if finite_count else None,
            "residual_max": max(residual_maxima) if residual_maxima else None,
        }
    return aggregate


def _episode_aggregate(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    if not episodes:
        raise ValueError("Evaluation contains no test episodes.")
    costs = [float(episode["economic_cost"]) for episode in episodes]
    episode_returns = [episode.get("episode_return") for episode in episodes]
    if any(value is None for value in episode_returns) and not all(
        value is None for value in episode_returns
    ):
        raise ValueError("Evaluation episode return availability changed.")
    normalized_violations = [
        float(episode["normalized_constraint_violation"]) for episode in episodes
    ]
    for index, episode in enumerate(episodes):
        if (
            type(episode.get("terminated")) is not bool
            or type(episode.get("truncated")) is not bool
        ):
            raise ValueError(f"Evaluation episode {index} has invalid end flags.")
        if not episode["terminated"] and not episode["truncated"]:
            raise ValueError(f"Evaluation episode {index} has no terminal event.")
    return {
        "episode_count": len(episodes),
        "step_count": sum(episode["step_count"] for episode in episodes),
        "episode_return_mean": (
            None
            if episode_returns[0] is None
            else mean(float(value) for value in episode_returns)
        ),
        "economic_cost_total": sum(costs),
        "economic_cost_mean": mean(costs),
        "economic_cost_median": median(costs),
        "economic_cost_std": pstdev(costs),
        "normalized_constraint_violation_mean": mean(normalized_violations),
        "terminated_count": sum(episode["terminated"] for episode in episodes),
        "truncated_count": sum(episode["truncated"] for episode in episodes),
        "agent_constraints": _constraint_aggregate(episodes, "agent_constraints"),
        "global_constraints": _constraint_aggregate(episodes, "global_constraints"),
        "solvers": _solver_aggregate(episodes),
    }


def _validate_evaluation(
    run_directory: Path,
    opened_bundle: RunBundle,
    metadata: dict[str, Any],
    evaluation: dict[str, Any],
    test_episode_ids: list[int],
    label: str,
) -> tuple[dict[str, Any], str, str]:
    resolved_config = _read_object(run_directory / "resolved_config.json")["config"]
    constraint_mode = resolved_config["constraint_mode"]
    for name, expected in {
        "schema_version": "1.0.0",
        "mode": "independent",
        "constraint_mode": constraint_mode,
        "deterministic": True,
        "information_set": "current_observation",
        "kpi_denominator_policy": KPI_DENOMINATOR_POLICY,
        "evaluation_seeds": [314159],
    }.items():
        _require_equal(evaluation.get(name), expected, f"{label} evaluation {name}")
    _require_equal(
        evaluation.get("run_identity"),
        opened_bundle.identity.to_document(),
        f"{label} evaluation run identity",
    )
    protocol = evaluation.get("protocol")
    if not isinstance(protocol, dict):
        raise ValueError(f"{label} evaluation has no protocol object.")
    evaluation_id = _require_sha256(
        evaluation.get("evaluation_id"), f"{label} evaluation ID"
    )
    _require_equal(
        evaluation_id,
        fingerprint_json(protocol),
        f"{label} evaluation protocol fingerprint",
    )
    for name, expected in {
        "schema_version": "1.0.0",
        "mode": "independent",
        "constraint_mode": constraint_mode,
        "deterministic": True,
        "information_set": "current_observation",
        "requested_max_episodes": None,
        "evaluation_seeds": [314159],
    }.items():
        _require_equal(protocol.get(name), expected, f"{label} protocol {name}")

    selection = _read_object(run_directory / "selection.json")
    selected_policy = protocol.get("selected_policy")
    _require_equal(selected_policy, selection.get("policy"), "selected policy")
    policy_path = resolve_run_artifact(
        run_directory,
        selected_policy,
        label="Selected policy",
    )
    selected_policy_sha256 = _require_sha256(
        protocol.get("selected_policy_sha256"),
        f"{label} selected policy",
    )
    _require_equal(
        file_sha256(policy_path),
        selected_policy_sha256,
        f"{label} selected policy bytes",
    )

    per_seed = evaluation.get("per_seed")
    if not isinstance(per_seed, list) or len(per_seed) != 1:
        raise ValueError(f"{label} requires exactly one evaluation seed record.")
    seed_record = per_seed[0]
    _require_equal(seed_record.get("seed"), 314159, f"{label} evaluation seed")
    episodes = seed_record.get("episodes")
    if not isinstance(episodes, list):
        raise ValueError(f"{label} has no episode records.")
    _require_equal(
        [episode.get("source_block_id") for episode in episodes],
        test_episode_ids,
        f"{label} exact test episode IDs",
    )
    for index, episode in enumerate(episodes):
        _require_equal(episode.get("evaluation_seed"), 314159, f"{label} episode seed")
        _require_equal(episode.get("episode_index"), index, f"{label} episode index")
    protocol_seeds = protocol.get("episodes_by_seed")
    if not isinstance(protocol_seeds, list) or len(protocol_seeds) != 1:
        raise ValueError(f"{label} protocol has invalid episode metadata.")
    _require_equal(protocol_seeds[0].get("seed"), 314159, "protocol episode seed")
    projected_episodes = [
        {
            name: episode.get(name)
            for name in (
                "episode_index",
                "source_block_id",
                "timeline_start",
                "timeline_end",
                "manifest_step",
            )
        }
        for episode in episodes
    ]
    _require_equal(
        protocol_seeds[0].get("episodes"),
        projected_episodes,
        f"{label} protocol episode metadata",
    )
    try:
        expected_aggregate = _episode_aggregate(episodes)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{label} episode aggregation failed.") from error
    _require_numeric_tree(
        seed_record.get("aggregate"), expected_aggregate, f"{label} seed aggregate"
    )
    _require_numeric_tree(
        evaluation.get("aggregate"), expected_aggregate, f"{label} top aggregate"
    )

    report_relative = f"evaluations/{evaluation_id}.json"
    immutable_path = run_directory / report_relative
    immutable_report = _read_object(immutable_path)
    _require_equal(immutable_report, evaluation, f"{label} immutable evaluation")
    last_evaluation = metadata.get("details", {}).get("last_evaluation")
    if not isinstance(last_evaluation, dict):
        raise ValueError(f"{label} metadata has no completed evaluation record.")
    for name, expected in {
        "status": "completed",
        "evaluation_id": evaluation_id,
        "report": report_relative,
        "mode": "independent",
        "deterministic": True,
        "evaluation_seeds": [314159],
        "episode_count": len(test_episode_ids),
    }.items():
        _require_equal(last_evaluation.get(name), expected, f"{label} metadata {name}")
    return (
        expected_aggregate,
        file_sha256(immutable_path),
        selected_policy_sha256,
    )


def _runtime_identity(metadata: dict[str, Any]) -> dict[str, Any]:
    runtime = metadata.get("runtime")
    if not isinstance(runtime, dict):
        raise ValueError("Run metadata has no runtime object.")
    lockfile = runtime.get("lockfile")
    if not isinstance(lockfile, dict):
        raise ValueError("Run metadata has no lockfile evidence.")
    _require_sha256(lockfile.get("sha256"), "runtime lockfile")
    _require_equal(lockfile.get("path"), "uv.lock", "runtime lockfile path")
    if lockfile.get("installed_deviations") != {}:
        raise ValueError("Science baselines reject installed lockfile deviations.")
    for name in (
        "forbidden_environment_variables",
        "uncaptured_numerical_environment_variables",
    ):
        audit = runtime.get(name)
        if not isinstance(audit, list):
            raise ValueError(f"Run metadata has no {name} audit list.")
        if audit:
            raise ValueError(f"Science baselines reject non-empty {name}.")
    identity = {
        name: runtime.get(name)
        for name in (
            "python",
            "platform",
            "packages",
            "accelerator_packages",
            "accelerator_driver",
            "jax",
            "compile_environment",
            "lockfile",
        )
    }
    if (
        not isinstance(identity["packages"], dict)
        or not isinstance(identity["accelerator_packages"], dict)
        or not isinstance(identity["accelerator_driver"], dict)
        or not isinstance(identity["jax"], dict)
        or not isinstance(identity["compile_environment"], dict)
    ):
        raise ValueError("Run metadata has incomplete package/JAX evidence.")
    _require_equal(
        set(identity["packages"]),
        set(CORE_NUMERICAL_PACKAGES),
        "core numerical package set",
    )
    _require_equal(identity["jax"].get("backend"), "gpu", "science JAX backend")
    devices = identity["jax"].get("devices")
    if not isinstance(devices, list) or len(devices) != 1:
        raise ValueError("Science JAX runtime must expose exactly one GPU.")
    if any(
        not isinstance(device, dict) or device.get("platform") != "gpu"
        for device in devices
    ):
        raise ValueError("Science JAX runtime contains a non-GPU device.")
    _require_equal(
        set(identity["accelerator_packages"]),
        {"jax-cuda12-pjrt", "jax-cuda12-plugin"},
        "CUDA accelerator package set",
    )
    driver = identity["accelerator_driver"]
    driver_version = driver.get("version")
    if driver_version is None:
        if (
            driver.get("source") is not None
            or not isinstance(driver.get("reason"), str)
            or not driver["reason"]
        ):
            raise ValueError("Invalid unavailable GPU driver provenance.")
    elif (
        not isinstance(driver_version, str)
        or not driver_version
        or driver.get("source") != "nvidia-smi"
        or driver.get("reason") is not None
    ):
        raise ValueError("Invalid measured GPU driver provenance.")
    visible_devices = identity["compile_environment"].get("CUDA_VISIBLE_DEVICES")
    _require_equal(
        set(identity["compile_environment"]),
        {"CUDA_VISIBLE_DEVICES"},
        "science compile-environment fields",
    )
    if not isinstance(visible_devices, str) or not visible_devices.isdecimal():
        raise ValueError(
            "Science runs require one explicit CUDA_VISIBLE_DEVICES index."
        )
    locked_versions = lockfile.get("locked_numerical_versions")
    if not isinstance(locked_versions, dict):
        raise ValueError("Run metadata has no locked numerical versions.")
    installed_packages = identity["packages"] | identity["accelerator_packages"]
    for package, installed_version in installed_packages.items():
        if installed_version not in locked_versions.get(package, []):
            raise ValueError(
                f"Installed package {package!r} is absent from the locked versions."
            )
    return identity


def _validate_run(
    definition: BaselineDefinition,
    bundle: Path,
    report_record: dict[str, Any],
    expected_splits: dict[str, Any],
    expected_dataset_fingerprint: str,
    expected_source: dict[str, Any],
    selection: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    seed = report_record.get("training_seed")
    if seed not in EXPECTED_TRAIN_SEEDS:
        raise ValueError(f"Unexpected final-run seed: {seed!r}.")
    run_directory = Path(str(report_record.get("run_directory"))).resolve()
    try:
        run_directory.relative_to((bundle / "final_runs").resolve())
    except ValueError as error:
        raise ValueError(
            "Final run resolves outside the sweep final_runs directory."
        ) from error
    if not run_directory.is_dir():
        raise FileNotFoundError(f"Final run directory is missing: {run_directory}")
    opened_bundle = RunBundle.open(run_directory)
    _require_equal(
        report_record.get("run_identity"),
        opened_bundle.identity.fingerprint,
        f"final seed {seed} run identity",
    )

    metadata = _read_object(run_directory / "metadata.json")
    dataset_document = _read_object(run_directory / "dataset.json")
    resolved_document = _read_object(run_directory / "resolved_config.json")
    source_document = _read_object(run_directory / "source.json")
    report_path = Path(str(report_record.get("evaluation_report"))).resolve()
    _require_equal(
        report_path,
        (run_directory / "evaluation.json").resolve(),
        "evaluation report path",
    )
    evaluation = _read_object(report_path)

    _require_equal(metadata.get("schema_version"), "1.0.0", "metadata schema")
    _require_equal(metadata.get("algorithm"), definition.algorithm, "run algorithm")
    _require_equal(metadata.get("details", {}).get("status"), "completed", "run status")
    _require_equal(
        metadata.get("seeds", {}).get("training"), seed, "metadata training seed"
    )
    environment = metadata.get("environment")
    if not isinstance(environment, dict):
        raise ValueError("Run metadata has no environment object.")
    differentiability = environment.get("differentiability")
    if not isinstance(differentiability, dict):
        raise ValueError("Run metadata has no differentiability signature.")
    _require_equal(
        differentiability.get("certification_id"),
        definition.differentiability_certificate,
        "run differentiability certificate",
    )
    # The three-home HEMS pilot lies outside the exact four-step fixture, so
    # its own runtime status remains pending even though that fixture is certified.
    _require_equal(
        differentiability.get("status"),
        "pending",
        "run differentiability status",
    )

    config = resolved_document.get("config")
    if not isinstance(config, dict):
        raise ValueError("Final run has no resolved config.")
    for name, expected in {
        "algorithm": definition.algorithm,
        "seed": seed,
        "training_episode_order_seed": 20260801,
        "evaluation_seed": 314159,
        "validation_fraction": 0.25,
        "test_fraction": 0.25,
    }.items():
        _require_equal(config.get(name), expected, f"final config {name}")
    _require_equal(
        config.get("environment"),
        {"callable": ENVIRONMENT_CLASS_IDENTITIES[definition.environment_id]},
        "final config environment",
    )
    _require_tracking_disabled(config, "final config")
    candidate_fingerprint, base_fingerprint = _config_fingerprints(
        config,
        training_seed=seed,
    )
    _require_equal(
        candidate_fingerprint,
        selection.get("candidate_config_fingerprint"),
        "final candidate scientific config",
    )
    _require_equal(
        base_fingerprint,
        selection.get("base_config_fingerprint"),
        "final base scientific config",
    )

    dataset = dataset_document.get("dataset")
    if not isinstance(dataset, dict):
        raise ValueError("Final run has no dataset object.")
    _require_equal(dataset.get("portable"), True, "dataset portability")
    _require_equal(dataset.get("split_episode_ids"), expected_splits, "dataset splits")
    portable_dataset = {
        name: dataset.get(name)
        for name in (
            "release_id",
            "content_digest",
            "portable",
            "split_episode_ids",
        )
    }
    dataset_fingerprint = fingerprint_json(portable_dataset)
    _require_equal(
        dataset_fingerprint,
        expected_dataset_fingerprint,
        "final dataset fingerprint",
    )
    _require_equal(
        opened_bundle.identity.dataset_fingerprint,
        expected_dataset_fingerprint,
        "opened final dataset fingerprint",
    )
    _require_equal(
        metadata.get("identity", {}).get("dataset_fingerprint"),
        expected_dataset_fingerprint,
        "metadata dataset fingerprint",
    )

    source = source_document.get("source")
    if not isinstance(source, dict):
        raise ValueError("Final run has no source provenance.")
    _require_equal(
        _require_git_source(source, f"final seed {seed}"),
        expected_source,
        "final source provenance",
    )

    _validate_all_network_records(evaluation, f"final seed {seed}")
    aggregate, report_sha256, selected_policy_sha256 = _validate_evaluation(
        run_directory,
        opened_bundle,
        metadata,
        evaluation,
        expected_splits["test"],
        f"final seed {seed}",
    )
    _require_equal(
        aggregate.get("episode_count"),
        len(expected_splits["test"]),
        "test episode count",
    )
    _require_equal(
        report_record.get("episode_count"),
        aggregate.get("episode_count"),
        "final report episode count",
    )
    _require_equal(
        report_record.get("economic_cost_mean"),
        aggregate.get("economic_cost_mean"),
        "final report economic cost",
    )
    row = {
        "training_seed": seed,
        "run_identity": opened_bundle.identity.fingerprint,
        "source_fingerprint": opened_bundle.identity.source_fingerprint,
        "evaluation_id": evaluation.get("evaluation_id"),
        "evaluation_report_sha256": report_sha256,
        "selected_policy_sha256": selected_policy_sha256,
        "episode_count": aggregate.get("episode_count"),
        "step_count": aggregate.get("step_count"),
        "terminated_count": aggregate.get("terminated_count"),
        "truncated_count": aggregate.get("truncated_count"),
        "economic_cost_total": aggregate.get("economic_cost_total"),
        "economic_cost_mean": aggregate.get("economic_cost_mean"),
        "economic_cost_median": aggregate.get("economic_cost_median"),
        "economic_cost_std": aggregate.get("economic_cost_std"),
        "agent_constraints": aggregate.get("agent_constraints"),
        "global_constraints": aggregate.get("global_constraints"),
        "solvers": aggregate.get("solvers"),
    }
    return row, _runtime_identity(metadata), dataset


def _validate_schema(document: dict[str, Any]) -> None:
    schema = _read_object(SCHEMA_PATH)
    validator_class = jsonschema.validators.validator_for(schema)
    validator_class.check_schema(schema)
    validator_class(schema).validate(document)


def export_baseline(
    baseline_id: str,
    sweep_bundle: str | Path,
    *,
    uv_extra: str,
) -> dict[str, Any]:
    """Validate a completed sweep and return one portable science record."""
    _require_equal(uv_extra, "cuda12", "science uv extra")
    try:
        definition = BASELINES[baseline_id]
    except KeyError as error:
        available = ", ".join(sorted(BASELINES))
        raise ValueError(
            f"Unknown baseline {baseline_id!r}; choose {available}."
        ) from error
    bundle = Path(sweep_bundle).resolve()
    if not bundle.is_dir():
        raise FileNotFoundError(f"Sweep bundle does not exist: {bundle}")
    try:
        bundle_relative = bundle.relative_to(REPOSITORY_ROOT.resolve())
    except ValueError as error:
        raise ValueError(
            "Science sweep bundles must live inside the repository root."
        ) from error

    sweep = _read_object(bundle / "sweep.json")
    sweep_id, parent_lock, source = _validate_sweep_intent(definition, sweep)
    committed_lock_sha256 = _require_repository_revision(source["commit"])
    dataset = parent_lock.get("dataset")
    if not isinstance(dataset, dict):
        raise ValueError("Sweep parent lock has no dataset object.")
    _require_equal(dataset.get("portable"), True, "parent dataset portability")
    dataset_fingerprint = _require_sha256(
        parent_lock.get("dataset_fingerprint"), "parent dataset fingerprint"
    )
    _require_equal(
        fingerprint_json(dataset), dataset_fingerprint, "parent dataset fingerprint"
    )
    splits = dataset.get("split_episode_ids")
    if not isinstance(splits, dict) or set(splits) != {"train", "validation", "test"}:
        raise ValueError(
            "Parent dataset must define exact train/validation/test splits."
        )
    if any(not isinstance(ids, list) or not ids for ids in splits.values()):
        raise ValueError("Every science split must contain at least one episode ID.")
    if any(
        type(episode_id) is not int or episode_id < 0
        for episode_ids in splits.values()
        for episode_id in episode_ids
    ):
        raise ValueError("Science split episode IDs must be non-negative integers.")
    split_names = ("train", "validation", "test")
    split_sets = [set(splits[name]) for name in split_names]
    if any(
        len(splits[name]) != len(id_set)
        for name, id_set in zip(split_names, split_sets)
    ):
        raise ValueError("Science split episode IDs must be unique.")
    if any(
        split_sets[left] & split_sets[right] for left, right in ((0, 1), (0, 2), (1, 2))
    ):
        raise ValueError("Train, validation, and test episode IDs must be disjoint.")

    candidate_id, selection, child_runtimes = _validate_selection(
        bundle,
        sweep_id,
        dataset_fingerprint,
        definition.learning_rate,
        parent_lock["base_resolved_config"]["constraint_mode"],
        parent_lock["base_resolved_config"]["feasibility_tolerance"],
    )
    final_report = _read_object(bundle / "final_evaluations.json")
    for name, expected in {
        "sweep_id": sweep_id,
        "candidate_id": candidate_id,
        "test_opened_after_selection_lock": True,
    }.items():
        _require_equal(final_report.get(name), expected, f"final report {name}")
    final_fit = final_report.get("final_fit")
    if not isinstance(final_fit, dict):
        raise ValueError("Final report has no final_fit object.")
    for name, expected in {
        "training_seeds": list(EXPECTED_TRAIN_SEEDS),
        "data_policy": "train_only",
        "validation_fraction": 0.25,
        "split_episode_ids": splits,
    }.items():
        _require_equal(final_fit.get(name), expected, f"final fit {name}")

    run_records = final_report.get("runs")
    if not isinstance(run_records, list) or len(run_records) != 3:
        raise ValueError("A science baseline requires exactly three final runs.")
    _require_equal(
        sorted(record.get("training_seed") for record in run_records),
        list(EXPECTED_TRAIN_SEEDS),
        "final-run training seeds",
    )
    final_paths = {
        str(Path(record["run_directory"]).resolve()) for record in run_records
    }
    if (
        str(Path(str(selection.get("final_run_directory"))).resolve())
        not in final_paths
    ):
        raise ValueError("selection.json does not point to one declared final run.")

    rows: list[dict[str, Any]] = []
    runtimes: list[dict[str, Any]] = []
    datasets: list[dict[str, Any]] = []
    for record in run_records:
        row, runtime, run_dataset = _validate_run(
            definition,
            bundle,
            record,
            splits,
            dataset_fingerprint,
            source,
            selection,
        )
        rows.append(row)
        runtimes.append(runtime)
        datasets.append(run_dataset)
    rows.sort(key=lambda row: row["training_seed"])
    for index in range(1, len(runtimes)):
        _require_equal(runtimes[index], runtimes[0], "mixed runtime/lock/hardware")
        _require_equal(datasets[index], datasets[0], "mixed dataset/split evidence")
    for child_runtime in child_runtimes:
        _require_equal(
            child_runtime,
            runtimes[0],
            "selection/final runtime/lock/hardware",
        )
    _require_equal(
        runtimes[0]["lockfile"]["sha256"],
        committed_lock_sha256,
        "runtime lockfile versus evidence commit",
    )

    costs = [float(row["economic_cost_mean"]) for row in rows]
    cost_mean = mean(costs)
    cost_std = pstdev(costs)
    aggregate = final_report.get("aggregate")
    if not isinstance(aggregate, dict):
        raise ValueError("Final report has no aggregate object.")
    _require_equal(aggregate.get("run_count"), 3, "final aggregate run count")
    if not math.isclose(
        float(aggregate.get("economic_cost_mean")),
        cost_mean,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise ValueError("Final aggregate economic-cost mean is inconsistent.")
    if not math.isclose(
        float(aggregate.get("economic_cost_std")), cost_std, rel_tol=0.0, abs_tol=1e-12
    ):
        raise ValueError(
            "Final aggregate population standard deviation is inconsistent."
        )

    compile_environment = runtimes[0]["compile_environment"]
    command = ["env"]
    for name in REFERENCE_REPLAY_CLEAR_ENV_VARS:
        if name not in compile_environment:
            command.extend(("-u", name))
    command.extend(
        f"{name}={value}" for name, value in sorted(compile_environment.items())
    )
    command.extend(
        [
            "uv",
            "run",
            "--isolated",
            "--locked",
            "--extra",
            uv_extra,
            "sageflex",
            "sweep",
            definition.sweep_path,
            "--output",
            bundle_relative.as_posix(),
        ]
    )
    document = {
        "schema_version": SCHEMA_VERSION,
        "baseline": {
            "id": definition.baseline_id,
            "budget_tier": "practical_pilot",
            "claim": "protocol calibration; convergence is not claimed",
            "environment": definition.environment_id,
            "algorithm": definition.algorithm,
            "differentiability": {
                "status": definition.differentiability_status,
                "certificate_id": definition.differentiability_certificate,
                "note": definition.differentiability_note,
            },
        },
        "evaluation_protocol": {
            "mode": "independent",
            "deterministic": True,
            "information_set": "current_observation",
            "kpi_denominator_policy": KPI_DENOMINATOR_POLICY,
            "evaluation_seed": 314159,
        },
        "command": command,
        "sweep": {
            "sweep_id": sweep_id,
            "candidate_id": candidate_id,
            "train_seeds": list(EXPECTED_TRAIN_SEEDS),
            "validation_objective": selection["validation_objective"],
            "final_fit_data": "train_only",
        },
        "source": source,
        "dataset": {
            "fingerprint": dataset_fingerprint,
            "release_id": dataset.get("release_id"),
            "content_digest": dataset.get("content_digest"),
            "split_seed": 20260801,
            "split_episode_ids": splits,
        },
        "runtime": runtimes[0],
        # S=3 raw test rows. Each row is one independently trained final policy;
        # no test episode is collapsed across training seeds before this point.
        "rows": rows,
        "aggregate": {
            "seed_count": len(rows),
            "economic_cost_mean": {
                "mean": cost_mean,
                "population_std": cost_std,
            },
        },
    }
    _validate_schema(document)
    return document


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export a completed, three-seed SAGEflex science sweep."
    )
    parser.add_argument("--baseline", required=True, choices=sorted(BASELINES))
    parser.add_argument("--sweep-bundle", required=True, type=Path)
    parser.add_argument("--uv-extra", required=True, choices=("cuda12",))
    parser.add_argument("--output", required=True, type=Path)
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    document = export_baseline(
        args.baseline,
        args.sweep_bundle,
        uv_extra=args.uv_extra,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json_document(args.output, document)
    print(f"Science baseline evidence: {args.output.resolve()}")


if __name__ == "__main__":
    main()
