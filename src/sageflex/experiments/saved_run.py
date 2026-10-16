"""Read saved experiment inputs, selected policies, and evaluation evidence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .artifacts import (
    RunBundle,
    build_run_identity,
    environment_metadata_document,
    evaluation_report_fingerprint,
    load_policy_artifact,
    resolve_run_artifact,
)

if TYPE_CHECKING:
    from sageflex.algorithms.api import Policy
    from .runtime import ExperimentRuntime


def verify_run_compatibility(
    bundle: RunBundle,
    runtime: ExperimentRuntime,
) -> None:
    """Compare the saved scientific identity with the reconstructed experiment."""
    from .provenance import (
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
        config_path=runtime.resolved.config_path,
    )
    current = build_run_identity(
        runtime.resolved.algorithm_definition.name,
        environment_document(
            runtime.environment_metadata,
            runtime.environment,
        ),
        shape_document(
            runtime.environment_metadata,
            runtime.environment,
            runtime.episode_provider,
            runtime.resolved.config.num_parallel_envs,
        ),
        normalization_provenance(runtime.episode_provider),
        resolved_config_document(runtime.resolved.config),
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
                if "package_tree_sha256" in recorded_source else
                ". This legacy run has no portable package-content identity; "
                "use its recorded exact source/version. It is not upgraded automatically."
            )
        raise ValueError(
            "Run evaluation compatibility mismatch: " + ", ".join(mismatches)
            + source_hint
        )


def resolve_config_path(run_directory: Path) -> Path:
    """Find the Python configuration copied into the run."""
    copied = run_directory / "config.py"
    if not copied.is_file():
        raise FileNotFoundError(
            "This run has no reconstructable config.py; train from a config "
            "file before evaluating by run directory."
        )
    return copied


def selected_policy_path(run_directory: Path) -> Path:
    """Resolve selection.json to a policy file inside the run directory."""
    selection_path = run_directory / "selection.json"
    if not selection_path.is_file():
        raise FileNotFoundError(
            f"Run selection record is unavailable: {selection_path}"
        )
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    relative = selection.get("policy")
    if not isinstance(relative, str) or not relative:
        raise ValueError("selection.json policy must be a non-empty path.")
    return resolve_run_artifact(
        run_directory,
        relative,
        label="selection.json policy",
    )


def load_selected_policy(
    bundle: RunBundle,
    runtime: ExperimentRuntime,
) -> tuple[Policy, Path, str]:
    """Load the selected policy and return its path and exact file hash."""
    algorithm = runtime.resolved.algorithm_definition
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
