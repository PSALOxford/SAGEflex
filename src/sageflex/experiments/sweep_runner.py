"""Connect local sweeps to the single SAGEflex train/evaluate lifecycle."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
from statistics import mean, pstdev
import tempfile
from typing import Any

import numpy as np

from sageflex.data.profile_manifest import resolve_config_data_path
from sageflex.utils.local_imports import ProjectImports

from .artifacts import (
    RunBundle,
    _identity_config_document,
    canonical_json,
    fingerprint_json,
    read_metrics,
    write_json_document,
)
from .provenance import (
    capture_source_provenance,
    _capture_config_local_modules,
)
from .sweeps import (
    ChildRunResult,
    FinalFitData,
    FinalRunResult,
    JsonValue,
    SweepSelection,
    SweepSpec,
    run_sweep,
)


_RUNNER_OWNED_FIELDS = {
    "constraint_mode",
    "feasibility_tolerance",
    "num_agents",
    "run_name",
    "runs_directory",
    "seed",
    "selection_strategy",
    "config_source_path",
    "data_path",
}
_PARENT_DATA_FIELDS = {
    "dt",
    "episode_length",
    "hours",
    "training_episode_order_seed",
    "test_fraction",
    "validation_fraction",
}
_FAIRNESS_AND_OPERATIONAL_FIELDS = {
    "checkpoint_interval_chunks",
    "updates_per_chunk",
    "data_storage",
    "log_each_update",
    "evaluation_seed",
    "tracking_mode",
    "tracking_entity",
    "tracking_project",
    "validation_interval_chunks",
    "validation_seeds",
}


def load_sweep_spec(path: str | Path) -> SweepSpec:
    """Load a sweep and derive its selection protocol from the base algorithm."""
    source = Path(path).resolve()
    module = ProjectImports(source.parent).load_config(source)
    sweep = getattr(module, "sweep", None)
    if type(sweep) is not SweepSpec:
        raise TypeError("Sweep files must define exactly one SweepSpec named 'sweep'.")
    if (
        sweep.constraint_mode is not None
        or sweep.feasibility_tolerance is not None
    ):
        raise ValueError(
            "SweepSpec constraint_mode and feasibility_tolerance are derived "
            "from its base config; remove them from the sweep file."
        )
    base = Path(sweep.base_config_path)
    if not base.is_absolute():
        base = (source.parent / base).resolve()
    else:
        base = base.resolve()
    from sageflex.utils.config_loader import load_config

    base_config = load_config(str(base))
    if base_config.constraint_mode not in ("soft", "hard"):
        raise ValueError(
            f"Algorithm {base_config.algorithm_name!r} has no sweep constraint mode."
        )
    return replace(
        sweep,
        base_config_path=str(base),
        constraint_mode=base_config.constraint_mode,
        feasibility_tolerance=base_config.feasibility_tolerance,
    )


def run_sweep_file(
    spec_path: str | os.PathLike[str],
    *,
    output_directory: str | os.PathLike[str] | None = None,
    final_evaluation: bool = True,
) -> SweepSelection:
    """Run or resume ordinary child runs declared by one sweep file."""
    source = Path(spec_path).resolve()
    sweep = load_sweep_spec(source)
    if output_directory is None:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        output = Path("sweeps") / f"{timestamp}_{source.stem}"
    else:
        output = Path(output_directory)
    output = output.resolve()
    child_runner = SweepTrainingRun(
        sweep_directory=str(output),
        constraint_mode=sweep.constraint_mode,
        feasibility_tolerance=sweep.feasibility_tolerance,
    )
    final_runner = (
        SweepFinalEvaluation(str(output)) if final_evaluation else None
    )
    child_validator = SweepRunValidator(
        str(output),
        sweep.constraint_mode,
        sweep.feasibility_tolerance,
    )
    selection = run_sweep(
        output,
        sweep,
        run_child=child_runner,
        run_seed_batch=child_runner.run_seeds,
        run_final=final_runner,
        context_identity=_runner_context(sweep),
        validate_completed_child=child_validator,
    )
    _write_compilation_report(output)
    print(
        "Sweep completed | "
        f"candidate={selection.candidate_id} | "
        f"validation={selection.aggregate_validation_value:.6g}"
    )
    print(f"Sweep bundle: {output}")
    return selection


@dataclass(frozen=True, slots=True)
class _SelectedValidationMetric:
    validation_value: float
    normalized_constraint_violation: float
    feasible: bool | None


@dataclass(frozen=True, slots=True)
class SweepTrainingRun:
    """Pickle-safe callable that creates one ordinary sweep training run."""

    sweep_directory: str
    constraint_mode: str
    feasibility_tolerance: float | None

    def __call__(
        self, base_config_path: str, overrides: Mapping[str, JsonValue],
        seed: int, device: int | None,
    ) -> ChildRunResult:
        return self.run_seeds(base_config_path, overrides, (seed,), device)[0]

    def run_seeds(
        self, base_config_path: str, overrides: Mapping[str, JsonValue],
        seeds: tuple[int, ...], device: int | None,
    ) -> tuple[ChildRunResult, ...]:
        from sageflex.utils.config_loader import load_config

        sweep_directory = Path(self.sweep_directory)
        sweep_id = _sweep_id(sweep_directory)
        sweep_document = _read_json(sweep_directory / "sweep.json")
        sweep_paths = tuple(
            _normalise_override_path(path)
            for path in sweep_document["spec"]["parameters"]
        )
        planned = []
        for seed in seeds:
            config_path = _write_generated_config(
                sweep_directory,
                Path(base_config_path),
                overrides,
                seed,
                stage="selection",
                candidate_id=None,
            )
            config = load_config(str(config_path))
            if config.selection_strategy != "validation":
                raise ValueError(
                    "Sweep child configs require selection_strategy='validation'; "
                    "test data cannot substitute for model selection."
                )
            if (
                config.constraint_mode != self.constraint_mode
                or config.feasibility_tolerance != self.feasibility_tolerance
            ):
                raise ValueError(
                    "Sweep selection protocol does not match the base config."
                )
            run_directory = sweep_directory / "runs" / config_path.stem
            planned.append((config, config_path, run_directory))
        bundles = _run_or_resume_training(
            planned, sweep_id=sweep_id,
            data_path=resolve_config_data_path(
                planned[0][0].data_path, config_path=base_config_path,
            ),
        )
        results = []
        for seed, (_, _, run_directory), bundle in zip(seeds, planned, bundles, strict=True):
            metadata = _read_json(run_directory / "metadata.json")
            if device is not None:
                runtime = metadata["runtime"]["jax"]
                if runtime["backend"] != "gpu" or len(runtime["devices"]) != 1:
                    raise RuntimeError(
                        f"GPU child {device} did not run on exactly one GPU."
                    )
                if os.environ.get("CUDA_VISIBLE_DEVICES") != str(device):
                    raise RuntimeError(
                        f"GPU child {device} lost its fixed visible-device assignment."
                    )
            selected = _read_selected_validation_metric(
                run_directory,
                self.constraint_mode,
                self.feasibility_tolerance,
            )
            candidate_fingerprint, base_fingerprint = _sweep_config_fingerprints(
                run_directory,
                training_seed=seed,
                sweep_paths=sweep_paths,
            )
            results.append(ChildRunResult(
                run_directory=str(run_directory),
                validation_value=selected.validation_value,
                normalized_constraint_violation=(
                    selected.normalized_constraint_violation
                ),
                feasible=selected.feasible,
                run_identity=bundle.identity.fingerprint,
                dataset_fingerprint=bundle.identity.dataset_fingerprint,
                config_fingerprint=bundle.identity.config_fingerprint,
                candidate_config_fingerprint=candidate_fingerprint,
                base_config_fingerprint=base_fingerprint,
                compilation_signature=_compilation_signature(run_directory),
            ))
        return tuple(results)


@dataclass(frozen=True, slots=True)
class SweepRunValidator:
    """Reopen each official child bundle before selection or resume."""

    sweep_directory: str
    constraint_mode: str
    feasibility_tolerance: float | None

    def __call__(self, record: Mapping[str, Any]) -> None:
        run_directory = Path(record["run_directory"])
        bundle = RunBundle.open(run_directory)
        identity_fields = {
            "run_identity": bundle.identity.fingerprint,
            "dataset_fingerprint": bundle.identity.dataset_fingerprint,
            "config_fingerprint": bundle.identity.config_fingerprint,
        }
        for name, actual in identity_fields.items():
            if record[name] != actual:
                raise ValueError(
                    f"Completed child journal {name} does not match its RunBundle."
                )

        sweep = _read_json(Path(self.sweep_directory) / "sweep.json")
        sweep_paths = tuple(
            _normalise_override_path(path)
            for path in sweep["spec"]["parameters"]
        )
        resolved_config = _read_json(
            run_directory / "resolved_config.json"
        ).get("config")
        if not isinstance(resolved_config, Mapping):
            raise ValueError("Completed child has no resolved config object.")
        overrides = record.get("overrides")
        if not isinstance(overrides, Mapping):
            raise ValueError("Completed child journal has no overrides object.")
        requested_overrides = {
            _normalise_override_path(path): value
            for path, value in overrides.items()
        }
        if set(requested_overrides) != set(sweep_paths):
            raise ValueError(
                "Completed child journal overrides do not match the swept paths."
            )
        for path in sweep_paths:
            requested_value = requested_overrides[path]
            actual_value = _read_resolved_config_setting(resolved_config, path)
            if canonical_json(actual_value) != canonical_json(requested_value):
                raise ValueError(
                    "Completed child resolved config ignored requested override "
                    f"{'.'.join(path)!r}."
                )
        candidate_fingerprint, base_fingerprint = _sweep_config_fingerprints(
            run_directory,
            training_seed=record["seed"],
            sweep_paths=sweep_paths,
        )
        if record["candidate_config_fingerprint"] != candidate_fingerprint:
            raise ValueError(
                "Completed child candidate config does not match its RunBundle."
            )
        if record["base_config_fingerprint"] != base_fingerprint:
            raise ValueError(
                "Completed child base config does not match its RunBundle."
            )
        if record["compilation_signature"] != _compilation_signature(
            run_directory
        ):
            raise ValueError(
                "Completed child compilation signature does not match its RunBundle."
            )
        selected = _read_selected_validation_metric(
            run_directory,
            self.constraint_mode,
            self.feasibility_tolerance,
        )
        if not math.isclose(
            float(record["validation_value"]),
            selected.validation_value,
            rel_tol=0.0,
            abs_tol=0.0,
        ):
            raise ValueError(
                "Completed child validation value does not match its selected "
                "metric record."
            )
        if not math.isclose(
            float(record["normalized_constraint_violation"]),
            selected.normalized_constraint_violation,
            rel_tol=0.0,
            abs_tol=0.0,
        ) or record["feasible"] != selected.feasible:
            raise ValueError(
                "Completed child constraint evidence does not match its selection."
            )


@dataclass(frozen=True, slots=True)
class SweepFinalEvaluation:
    """Evaluate selected runs on test data after ``selection.json`` is locked."""

    sweep_directory: str

    def __call__(
        self,
        base_config_path: str,
        overrides: Mapping[str, JsonValue],
        candidate_id: str,
    ) -> FinalRunResult:
        from sageflex.utils.config_loader import load_config

        from .evaluation import run_evaluation
        from .provenance import resolved_config_document

        sweep_directory = Path(self.sweep_directory)
        selection = _read_json(sweep_directory / "selection.json")
        if selection.get("locked") is not True:
            raise RuntimeError("Test evaluation requires a locked sweep selection.")
        sweep = _read_json(sweep_directory / "sweep.json")
        locked_source = sweep["context_identity"]["source"]
        if _source_identity(Path(base_config_path)) != locked_source:
            raise ValueError(
                "Sweep source identity changed after validation selection lock."
            )
        train_seeds = tuple(sweep["spec"]["train_seeds"])
        final_fit_data = sweep["spec"]["final_fit_data"]
        sweep_paths = tuple(
            _normalise_override_path(path)
            for path in sweep["spec"]["parameters"]
        )
        selected_children = _selected_child_runs(sweep_directory, candidate_id)
        selected_bundles = tuple(RunBundle.open(path) for path in selected_children)
        if any(
            bundle.identity.dataset_fingerprint
            != selection["dataset_fingerprint"]
            for bundle in selected_bundles
        ):
            raise ValueError("Selected child dataset identity changed after lock.")
        reference_dataset = _read_json(selected_children[0] / "dataset.json")[
            "dataset"
        ]
        selected_scientific_config = _seedless_scientific_config(
            _read_json(selected_children[0] / "resolved_config.json")["config"]
        )
        if (
            fingerprint_json(selected_scientific_config)
            != selection["candidate_config_fingerprint"]
        ):
            raise ValueError(
                "Selected child resolved config changed after selection lock."
            )
        selected_base_config = deepcopy(selected_scientific_config)
        for path in sweep_paths:
            _remove_sweep_path(selected_base_config, path)
        if (
            fingerprint_json(selected_base_config)
            != selection["base_config_fingerprint"]
        ):
            raise ValueError(
                "Selected child no longer matches the locked sweep base config."
            )
        reference_splits = reference_dataset["split_episode_ids"]
        if final_fit_data == "train_only":
            final_splits = {
                split: list(reference_splits[split])
                for split in ("train", "validation", "test")
            }
        elif final_fit_data == "train_plus_validation":
            final_splits = {
                "train": [
                    *reference_splits["train"],
                    *reference_splits["validation"],
                ],
                "validation": [],
                "test": list(reference_splits["test"]),
            }
        else:
            raise ValueError(f"Unknown final-fit data policy: {final_fit_data!r}.")
        expected_final_config = deepcopy(selected_scientific_config)
        if final_fit_data == "train_plus_validation":
            expected_final_config["validation_fraction"] = 0.0
            expected_final_config["selection_strategy"] = "final"
            expected_final_config["validation_seeds"] = []

        planned_runs = []
        for seed in train_seeds:
            config_path = _write_generated_config(
                sweep_directory,
                Path(base_config_path),
                overrides,
                seed,
                stage="final_fit",
                candidate_id=candidate_id,
                final_fit_data=final_fit_data,
            )
            config = load_config(str(config_path))
            final_scientific_config = _seedless_scientific_config(
                resolved_config_document(config),
                training_seed=seed,
            )
            if (
                fingerprint_json(final_scientific_config)
                != fingerprint_json(expected_final_config)
            ):
                raise ValueError(
                    "Final-fit resolved config differs from the locked selected "
                    "candidate beyond its declared data policy."
                )
            final_base_config = deepcopy(final_scientific_config)
            if final_fit_data == "train_plus_validation":
                final_base_config["validation_fraction"] = (
                    selected_scientific_config["validation_fraction"]
                )
                final_base_config["selection_strategy"] = (
                    selected_scientific_config["selection_strategy"]
                )
                final_base_config["validation_seeds"] = (
                    selected_scientific_config["validation_seeds"]
                )
            for path in sweep_paths:
                _remove_sweep_path(final_base_config, path)
            if (
                fingerprint_json(final_base_config)
                != selection["base_config_fingerprint"]
            ):
                raise ValueError(
                    "Final-fit config changed the locked non-swept base intent."
                )
            planned_runs.append(
                (
                    seed,
                    config_path,
                    config,
                    sweep_directory / "final_runs" / config_path.stem,
                )
            )

        completed_runs = []
        reports = []
        costs = []
        for seed, config_path, config, run_directory in planned_runs:
            if (
                final_fit_data == "train_plus_validation"
                and (
                    config.validation_fraction != 0.0
                    or config.selection_strategy != "final"
                    or config.validation_seeds
                )
            ):
                raise RuntimeError(
                    "Train-plus-validation final fit requires explicit final "
                    "selection with no validation split or seeds."
                )
        batch_size = sweep["spec"].get("num_parallel_seeds", 1)
        for offset in range(0, len(planned_runs), batch_size):
            seed_batch = planned_runs[offset:offset + batch_size]
            bundles = _run_or_resume_training(
                tuple((config, path, directory) for _, path, config, directory in seed_batch),
                sweep_id=selection["sweep_id"],
                data_path=resolve_config_data_path(
                    seed_batch[0][2].data_path, config_path=base_config_path,
                ),
                saved_split_episode_ids=final_splits,
            )
            for (seed, _, _, run_directory), bundle in zip(seed_batch, bundles, strict=True):
                final_dataset = _read_json(run_directory / "dataset.json")["dataset"]
                if (
                    final_dataset["content_digest"]
                    != reference_dataset["content_digest"]
                    or final_dataset["split_episode_ids"] != final_splits
                ):
                    raise ValueError(
                        "Final fit changed dataset content or its locked split protocol."
                    )
                completed_runs.append((seed, run_directory, bundle))

        # No test signal is opened until every seed's final fit is complete.
        for seed, run_directory, bundle in completed_runs:
            evaluation = run_evaluation(run_directory)
            costs.append(evaluation.aggregate.economic_cost_mean)
            reports.append(
                {
                    "run_directory": str(run_directory),
                    "run_identity": bundle.identity.fingerprint,
                    "training_seed": seed,
                    "evaluation_report": str(run_directory / "evaluation.json"),
                    "episode_count": evaluation.aggregate.episode_count,
                    "economic_cost_mean": (
                        evaluation.aggregate.economic_cost_mean
                    ),
                }
            )
        write_json_document(
            sweep_directory / "final_evaluations.json",
            {
                "schema_version": "1.0.0",
                "sweep_id": selection["sweep_id"],
                "candidate_id": candidate_id,
                "test_opened_after_selection_lock": True,
                "final_fit": {
                    "training_seeds": list(train_seeds),
                    "data_policy": final_fit_data,
                    "validation_fraction": config.validation_fraction,
                    "split_episode_ids": final_splits,
                },
                "aggregate": {
                    "run_count": len(costs),
                    "economic_cost_mean": mean(costs),
                    "economic_cost_std": pstdev(costs),
                },
                "runs": reports,
            },
        )
        return FinalRunResult(str(completed_runs[0][1]))


def _run_or_resume_training(
    planned: Sequence[tuple[Any, Path, Path]],
    *,
    sweep_id: str,
    data_path: Path,
    saved_split_episode_ids: Mapping[str, Sequence[int]] | None = None,
) -> tuple[RunBundle, ...]:
    """Reuse completed runs, then train or resume only the pending seeds."""
    from .training import run_seed_training, run_training

    pending = []
    resumes = []
    for config, path, directory in planned:
        resume_from = None
        if directory.exists():
            RunBundle.open(directory)
            if _read_json(directory / "metadata.json")["details"]["status"] == "completed":
                continue
            resume_from = directory
        pending.append((config, path, directory))
        resumes.append(resume_from)
    if len(pending) == 1:
        config, path, directory = pending[0]
        results = (run_training(
            config, config_path=path, output_directory=directory,
            resume_from=resumes[0], sweep_id=sweep_id, data_path=data_path,
            saved_split_episode_ids=saved_split_episode_ids,
        ),)
    elif pending:
        results = run_seed_training(
            tuple(config for config, _, _ in pending),
            output_directories=tuple(directory for _, _, directory in pending),
            resume_from=resumes, sweep_id=sweep_id, data_path=data_path,
            saved_split_episode_ids=saved_split_episode_ids,
        )
    else:
        results = ()
    if any(result.interrupted for result in results):
        raise RuntimeError("Interrupted training cannot complete a sweep task.")
    return tuple(RunBundle.open(directory) for _, _, directory in planned)


def _write_generated_config(
    sweep_directory: Path,
    base_config_path: Path,
    overrides: Mapping[str, JsonValue],
    seed: int,
    *,
    stage: str,
    candidate_id: str | None,
    final_fit_data: FinalFitData = "train_only",
) -> Path:
    """Copy source and append explicit selection or final-fit assignments."""
    from sageflex.utils.config_loader import _build_config, _load_config_source

    base_config_path = base_config_path.resolve()
    raw_config, source_hashes = _load_config_source(str(base_config_path))
    loaded = _build_config(
        raw_config, config_source_path=str(base_config_path),
        loaded_source_hashes=source_hashes,
    )
    assignments = [
        (_normalise_override_path(path), value)
        for path, value in sorted(overrides.items())
    ]
    canonical_paths = tuple(path for path, _ in assignments)
    if len(set(canonical_paths)) != len(canonical_paths):
        raise ValueError(
            "Sweep parameter aliases resolve to the same config field."
        )
    for path, _ in assignments:
        _validate_override_path(path, raw_config, loaded)

    child_key = fingerprint_json(
        {"overrides": dict(overrides), "seed": seed}
    )[:16]
    if stage == "selection" and candidate_id is None:
        config_directory = sweep_directory / "configs"
        runs_directory = sweep_directory / "runs"
        stem = f"child-{child_key}-seed-{seed}"
    elif stage == "final_fit" and candidate_id is not None:
        config_directory = sweep_directory / "final_configs"
        runs_directory = sweep_directory / "final_runs"
        stem = f"final-{candidate_id}-seed-{seed}"
    else:
        raise ValueError("Generated config stage and candidate_id disagree.")
    config_path = config_directory / f"{stem}.py"
    lines = [base_config_path.read_text(encoding="utf-8").rstrip(), ""]
    lines.extend(_assignment_line(path, value) for path, value in assignments)
    lines.extend(
        (
            f"config['seed'] = {seed!r}",
            *(
                (
                    "config['validation_fraction'] = 0.0",
                    "config['selection_strategy'] = 'final'",
                    "config['validation_seeds'] = ()",
                )
                if (
                    stage == "final_fit"
                    and final_fit_data == "train_plus_validation"
                )
                else ()
            ),
            f"config['runs_directory'] = {str(runs_directory)!r}",
            f"config['run_name'] = {stem!r}",
            "",
        )
    )
    config_text = "\n".join(lines)
    _prepare_generated_config_directory(config_directory)
    local_sources = _capture_config_local_modules(
        base_config_path,
        source_root=base_config_path.parent,
        git_root=None,
    )
    _write_generated_local_sources(config_directory, local_sources)
    if config_path.is_symlink():
        raise ValueError(
            f"Generated config path cannot be a symbolic link: {config_path}"
        )
    if config_path.exists():
        if config_path.read_text(encoding="utf-8") != config_text:
            raise ValueError(f"Generated child config changed: {config_path}")
        return config_path
    _atomic_write_text(config_path, config_text)
    return config_path


def _write_generated_local_sources(
    config_directory: Path,
    local_sources: Mapping[str, bytes],
) -> None:
    """Publish the config-local imports needed by generated sweep configs."""
    for relative_path, source_bytes in sorted(local_sources.items()):
        relative = PurePosixPath(relative_path)
        if (
            relative.is_absolute()
            or len(relative.parts) < 2
            or relative.parts[0] != "local_source"
            or ".." in relative.parts
        ):
            raise ValueError(
                "Generated config-local source must be below local_source/: "
                f"{relative_path}"
            )
        parent = config_directory
        for part in relative.parts[:-1]:
            parent /= part
            if parent.is_symlink():
                raise ValueError(
                    "Generated config-local source parent cannot be a "
                    f"symbolic link: {parent}"
                )
            if parent.exists() and not parent.is_dir():
                raise ValueError(
                    f"Generated config-local source parent is not a directory: "
                    f"{parent}"
                )
            parent.mkdir(exist_ok=True)
        destination = config_directory.joinpath(*relative.parts)
        if destination.is_symlink():
            raise ValueError(
                "Generated config-local source cannot be a symbolic link: "
                f"{destination}"
            )
        if destination.exists():
            if not destination.is_file():
                raise ValueError(
                    f"Generated config-local source is not a file: {destination}"
                )
            if destination.read_bytes() != source_bytes:
                raise ValueError(
                    f"Generated config-local source changed: {destination}"
                )
            continue
        _atomic_write_bytes(destination, source_bytes)


def _prepare_generated_config_directory(config_directory: Path) -> None:
    """Create one generated-config directory without following a leaf link."""
    if config_directory.is_symlink():
        raise ValueError(
            f"Generated config directory cannot be a symbolic link: "
            f"{config_directory}"
        )
    if config_directory.exists() and not config_directory.is_dir():
        raise ValueError(
            f"Generated config path is not a directory: {config_directory}"
        )
    config_directory.mkdir(parents=True, exist_ok=True)


def _normalise_override_path(path: str) -> tuple[str, ...]:
    parts = tuple(path.split("."))
    if parts[0] == "algorithm":
        parts = parts[1:]
    if not parts:
        raise ValueError("An override path cannot name only 'algorithm'.")
    return parts


def _read_resolved_config_setting(
    config: Mapping[str, Any],
    path: tuple[str, ...],
) -> Any:
    node: Any = config
    joined = ".".join(path)
    for name in path:
        if not isinstance(node, Mapping) or name not in node:
            raise ValueError(
                f"Completed child resolved config lacks override path {joined!r}."
            )
        node = node[name]
    return node


def _validate_override_path(
    path: tuple[str, ...],
    raw_config: Mapping[str, Any],
    loaded_config: Any,
) -> None:
    field = path[0]
    joined = ".".join(path)
    if field in _RUNNER_OWNED_FIELDS or field.startswith("run_"):
        raise ValueError(
            f"Sweep parameter {joined!r} is runner-owned and cannot be swept."
        )
    if field in _PARENT_DATA_FIELDS or path == ("profile_assignments", "path"):
        raise ValueError(
            f"Sweep parameter {joined!r} is fixed by the parent dataset/split "
            "lock and cannot be swept."
        )
    if field in _FAIRNESS_AND_OPERATIONAL_FIELDS:
        raise ValueError(
            f"Sweep parameter {joined!r} controls evaluation fairness or "
            "orchestration and cannot be swept."
        )
    if not hasattr(loaded_config, field) or field == "config_source_path":
        raise ValueError(f"Unknown sweep config field: {field!r}.")
    if len(path) == 1:
        return
    node: Any = raw_config.get(path[0])
    for name in path[1:]:
        if not isinstance(node, Mapping) or name not in node:
            raise ValueError(f"Unknown nested sweep config path: {joined!r}.")
        node = node[name]


def _assignment_line(path: tuple[str, ...], value: JsonValue) -> str:
    target = "config" + "".join(f"[{name!r}]" for name in path)
    return f"{target} = {value!r}"


def _read_selected_validation_metric(
    run_directory: Path,
    constraint_mode: str,
    feasibility_tolerance: float | None,
) -> _SelectedValidationMetric:
    from .validation import selection_from_records

    selection = _read_json(run_directory / "selection.json")
    if selection.get("split") != "validation" or selection.get(
        "constraint_mode"
    ) != constraint_mode:
        raise ValueError(
            "Child run selection does not match the sweep constraint mode."
        )
    metric = (
        "episode_return_mean"
        if constraint_mode == "soft"
        else "economic_cost_mean"
    )
    matching_records = tuple(
        record
        for record in read_metrics(run_directory / "metrics.jsonl")
        if record.kind == "evaluation"
        and record.split == "validation"
        and record.step == selection.get("step")
        and metric in record.metrics
        and "normalized_constraint_violation_mean" in record.metrics
    )
    selected_seeds = selection.get("validation_seeds")
    strategy = selection.get("strategy")
    if (
        strategy != "validation"
        or not isinstance(selected_seeds, list)
        or not selected_seeds
        or any(type(seed) is not int for seed in selected_seeds)
        or len(set(selected_seeds)) != len(selected_seeds)
        or len(matching_records) != len(selected_seeds)
        or {record.seed for record in matching_records} != set(selected_seeds)
    ):
        raise ValueError(
            "Child selection does not name one complete validation seed set."
        )
    recorded = selection_from_records(
        matching_records, constraint_mode, feasibility_tolerance,
    )
    recorded_violation = recorded.normalized_constraint_violation
    feasible = recorded.feasible
    if constraint_mode == "soft":
        recorded_value = recorded.episode_return_mean
        valid_contract = (
            selection.get("rule") == "maximize_episode_return"
            and selection.get("metric") == metric
            and selection.get("direction") == "maximize"
            and selection.get("seed_aggregation") == "mean"
            and selection.get("feasible") is None
        )
    elif constraint_mode == "hard":
        recorded_value = recorded.economic_cost_mean
        valid_contract = (
            selection.get("rule") == "feasibility_first"
            and selection.get("cost_metric") == metric
            and selection.get("violation_metric")
            == "normalized_constraint_violation_mean"
            and selection.get("seed_aggregation")
            == {"cost": "mean", "violation": "max"}
            and selection.get("feasibility_tolerance")
            == feasibility_tolerance
            and selection.get("feasible") == feasible
        )
    else:
        raise ValueError("constraint_mode must be exactly 'soft' or 'hard'.")
    if not valid_contract:
        raise ValueError("Child selection protocol is invalid.")
    score = selection.get("score")
    if type(score) not in {int, float} or not math.isfinite(float(score)):
        raise ValueError("Child validation score must be finite.")
    selected_violation = selection.get("normalized_constraint_violation")
    if type(selected_violation) not in {int, float}:
        raise ValueError("Child selected violation must be numeric.")
    if recorded_value != float(score):
        raise ValueError(
            "Child selection score is not backed by its validation metric records."
        )
    if not math.isclose(
        recorded_violation,
        float(selected_violation),
        rel_tol=0.0,
        abs_tol=0.0,
    ):
        raise ValueError(
            "Child selected violation is not backed by validation records."
        )
    return _SelectedValidationMetric(
        validation_value=float(score),
        normalized_constraint_violation=recorded_violation,
        feasible=feasible,
    )


def _compilation_signature(run_directory: Path) -> str:
    """Conservatively group only runs with identical compiled structure intent."""
    metadata = _read_json(run_directory / "metadata.json")
    config = _read_json(run_directory / "resolved_config.json")["config"]
    runtime = metadata["runtime"]
    jax_runtime = runtime["jax"]
    device_contract = sorted(
        (
            {
                "platform": device["platform"],
                "kind": device["kind"],
            }
            for device in jax_runtime["devices"]
        ),
        key=lambda device: (device["platform"], device["kind"]),
    )
    non_compiling_fields = {
        "checkpoint_interval_chunks",
        "data_storage",
        "log_each_update",
        "evaluation_seed",
        "run_name",
        "runs_directory",
        "seed",
        "training_episode_order_seed",
        "tracking_mode",
        "tracking_entity",
        "tracking_project",
        "validation_interval_chunks",
    }
    return fingerprint_json(
        {
            "algorithm": metadata["algorithm"],
            "environment": metadata["environment"],
            "shapes": metadata["shapes"],
            "compile_runtime": {
                "backend": jax_runtime["backend"],
                "devices": device_contract,
                "enable_x64": jax_runtime["enable_x64"],
                "default_matmul_precision": jax_runtime[
                    "default_matmul_precision"
                ],
                "default_prng_impl": jax_runtime["default_prng_impl"],
                "platform_version": jax_runtime["platform_version"],
                "jax": runtime["packages"]["jax"],
                "jaxlib": runtime["packages"]["jaxlib"],
            },
            "resolved_config": {
                name: value
                for name, value in config.items()
                if name not in non_compiling_fields
            },
        }
    )


def _sweep_config_fingerprints(
    run_directory: Path,
    *,
    training_seed: int,
    sweep_paths: Sequence[tuple[str, ...]],
) -> tuple[str, str]:
    """Fingerprint candidate intent and its common non-swept base intent."""
    config = _read_json(run_directory / "resolved_config.json")["config"]
    scientific_config = _seedless_scientific_config(
        config,
        training_seed=training_seed,
    )
    candidate_fingerprint = fingerprint_json(scientific_config)
    for path in sweep_paths:
        _remove_sweep_path(scientific_config, path)
    return candidate_fingerprint, fingerprint_json(scientific_config)


def _seedless_scientific_config(
    resolved_config: Mapping[str, Any],
    *,
    training_seed: int | None = None,
) -> dict[str, Any]:
    """Remove only RunIdentity operations and the declared training seed."""
    scientific_config = _identity_config_document(resolved_config)
    if "seed" not in scientific_config:
        raise ValueError("Resolved config has no training seed.")
    recorded_seed = scientific_config.pop("seed")
    if training_seed is not None and recorded_seed != training_seed:
        raise ValueError(
            "Resolved config seed does not match its declared training seed."
        )
    return scientific_config


def _selected_child_runs(
    sweep_directory: Path,
    candidate_id: str,
) -> tuple[Path, ...]:
    paths = []
    for line in (sweep_directory / "child_runs.jsonl").read_text(
        encoding="utf-8"
    ).splitlines():
        record = json.loads(line)
        if (
            record.get("candidate_id") == candidate_id
            and record.get("status") == "completed"
        ):
            path = record.get("run_directory")
            if isinstance(path, str):
                paths.append(Path(path).resolve())
    unique = tuple(dict.fromkeys(paths))
    if not unique:
        raise RuntimeError("Selected candidate has no completed child runs.")
    return unique


def _write_compilation_report(sweep_directory: Path) -> None:
    """Group ordinary child timings by their recorded JAX structure."""
    groups: dict[str, dict[str, Any]] = {}
    seed_executions: dict[str, Any] = {}
    run_identities: dict[str, str] = {}
    for line in (sweep_directory / "child_runs.jsonl").read_text(
        encoding="utf-8"
    ).splitlines():
        record = json.loads(line)
        if record.get("status") != "completed":
            continue
        run_directory = Path(record["run_directory"]).resolve()
        # Repeated candidates and journal replay can reference the same run.
        if str(run_directory) in run_identities:
            continue
        bundle = RunBundle.open(run_directory)
        metadata = _read_json(run_directory / "metadata.json")
        signature = record["compilation_signature"]
        execution = metadata["details"].get("seed_execution")
        if execution is not None:
            seed_executions[execution["id"]] = execution
        group = groups.setdefault(
            signature,
            {
                "run_count": 0,
                "compile_seconds": [],
                "steady_seconds": [],
                "seed_batch_sizes": [],
            },
        )
        group["run_count"] += 1
        for size in metadata["details"].get("seed_batch_sizes", [1]):
            if size not in group["seed_batch_sizes"]:
                group["seed_batch_sizes"].append(size)
        group["compile_seconds"].append(
            float(metadata["details"]["compile_seconds"])
        )
        group["steady_seconds"].append(
            float(metadata["details"]["steady_seconds"])
        )
        run_identities[str(run_directory)] = bundle.identity.fingerprint
    write_json_document(
        sweep_directory / "compilation_groups.json",
        {
            "schema_version": "1.0.0",
            "groups": groups,
            "run_identities": run_identities,
            "seed_executions": seed_executions,
        },
    )


def _sweep_id(directory: Path) -> str:
    value = _read_json(directory / "sweep.json").get("sweep_id")
    if not isinstance(value, str) or not value:
        raise ValueError("sweep.json has no valid sweep_id.")
    return value


def _build_parent_lock(sweep: SweepSpec) -> dict[str, Any]:
    """Resolve scientific config and portable data before scheduling children."""
    from sageflex.utils.config_loader import _build_config, _load_config_source

    from .provenance import resolved_config_document

    config_path = Path(sweep.base_config_path).resolve()
    raw_config, source_hashes = _load_config_source(str(config_path))
    config = _build_config(
        raw_config, config_source_path=str(config_path),
        loaded_source_hashes=source_hashes,
    )
    if (
        config.constraint_mode != sweep.constraint_mode
        or config.feasibility_tolerance != sweep.feasibility_tolerance
    ):
        raise ValueError(
            "Sweep constraint protocol must match its base config."
        )
    override_paths = tuple(
        _normalise_override_path(path) for path in sweep.parameters
    )
    if len(set(override_paths)) != len(override_paths):
        raise ValueError("Sweep parameter aliases resolve to the same config field.")
    for path in override_paths:
        _validate_override_path(path, raw_config, config)

    scientific_config = _identity_config_document(
        resolved_config_document(config)
    )
    if "seed" not in scientific_config:
        raise ValueError("Base resolved config has no training seed.")
    scientific_config.pop("seed")
    for path in override_paths:
        _remove_sweep_path(scientific_config, path)

    dataset = _preflight_dataset(config, config_path)
    if dataset["portable"] is not True:
        raise ValueError("Sweeps require a portable dataset identity.")
    return {
        "base_resolved_config_fingerprint": fingerprint_json(scientific_config),
        "base_resolved_config": scientific_config,
        "dataset_fingerprint": fingerprint_json(dataset),
        "dataset": dataset,
    }


def _preflight_dataset(config: Any, config_path: Path) -> dict[str, Any]:
    """Resolve portable content and split IDs without initializing a JAX device."""
    from sageflex.data.profile_cache import (
        load_cached_profile_data,
        build_portable_dataset_identity,
    )
    from sageflex.data.profile_manifest import require_matching_profile_interval
    from sageflex.data.profile_source import resolve_profile_loading
    from sageflex.data.verification import require_verified_data
    from sageflex.data.providers import BaseEpisodeProvider
    from sageflex.envs.device_catalog import build_profile_requirements
    from sageflex.envs.networks.profiles import build_network_profile_requirements
    from sageflex.envs.tools.construction import (
        require_environment_class,
        resolve_environment_profile_specs,
    )

    profile_assignments = dict(config.profile_assignments)
    dataset_root = resolve_config_data_path(
        config.data_path,
        config_path=config_path,
    )
    profile_assignments["path"] = str(dataset_root)
    environment_class = require_environment_class(config)
    agent_spec, device_specs = resolve_environment_profile_specs(
        config,
        environment_class,
    )
    requirements = (
        *build_profile_requirements(
            config.agent_configs,
            device_specs,
            agent_spec,
        ),
        *build_network_profile_requirements(config, environment_class),
    )
    require_verified_data(
        dataset_root,
        requirements,
        config_path=config_path,
    )
    request = resolve_profile_loading(
        agent_configs=config.agent_configs,
        profile_assignments=profile_assignments,
        profile_requirements=requirements,
    )
    requirements = request.requirements
    dataset_root = request.dataset_root
    manifest = request.manifest
    require_matching_profile_interval(
        manifest["interval_seconds"],
        config.dt,
    )
    cached = load_cached_profile_data(
        agent_configs=config.agent_configs,
        profile_assignments=profile_assignments,
        profile_requirements=requirements,
        episode_length=config.episode_length,
    )
    signal_data = cached["profile_data"].signals
    try:
        # Parent identity scans source bytes even on a cache hit. This is a
        # one-time orchestration boundary, not the per-child loading path.
        identity = build_portable_dataset_identity(
            dataset_root=dataset_root,
            manifest=manifest,
            profile_requirements=requirements,
        )
        if identity != cached["dataset_identity"]:
            raise ValueError(
                "Profile source content differs from its persistent cache; "
                f"delete {cached['path']} and retry."
            )
        timeline = cached["profile_data"].timeline
        num_steps = int(timeline.shape[0])
        if num_steps % config.episode_length != 0:
            raise ValueError(
                f"Dataset length {num_steps} must be divisible by "
                f"episode_length={config.episode_length}."
            )
        splits = BaseEpisodeProvider.build_split_epoch_blocks(
            num_episode_blocks=num_steps // config.episode_length,
            test_fraction=config.test_fraction,
            validation_fraction=config.validation_fraction,
        )
        if config.test_fraction > 0.0 and not splits["test"].size:
            raise ValueError("Configured test_fraction produces no test episodes.")
        if config.validation_fraction > 0.0 and not splits["validation"].size:
            raise ValueError(
                "Configured validation_fraction produces no validation episodes."
            )
        return {
            "release_id": identity.dataset_id,
            "content_digest": identity.content_sha256,
            "portable": identity.portable,
            "split_episode_ids": {
                split: [int(episode_id) for episode_id in episode_ids]
                for split, episode_ids in splits.items()
            },
        }
    finally:
        for group_signals in signal_data.values():
            for values in group_signals.values():
                if isinstance(values, np.memmap) and values._mmap is not None:
                    values._mmap.close()


def _remove_sweep_path(
    scientific_config: dict[str, Any],
    path: tuple[str, ...],
) -> None:
    """Remove one validated sweep dimension from the common base intent."""
    node: dict[str, Any] = scientific_config
    for name in path[:-1]:
        child = node.get(name)
        if not isinstance(child, dict):
            # The shared RunIdentity intentionally omits operational fields.
            return
        node = child
    node.pop(path[-1], None)


def _runner_context(sweep: SweepSpec) -> dict[str, Any]:
    """Bind resume to the current checkout and official override adapter."""
    return {
        "source": _source_identity(Path(sweep.base_config_path)),
        "parent_lock": _build_parent_lock(sweep),
        "override_resolver_version": "1.0.0",
        "sweeps_sha256": hashlib.sha256(
            Path(__file__).with_name("sweeps.py").read_bytes()
        ).hexdigest(),
        "sweep_runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def _source_identity(config_path: Path) -> dict[str, Any]:
    repository = Path(__file__).resolve().parents[3]
    source, _, _ = capture_source_provenance(
        repository,
        {},
        config_path=config_path.resolve(),
    )
    return source.to_document()


def _read_json(path: Path) -> dict[str, Any]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return document


def _atomic_write_text(path: Path, payload: str) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
