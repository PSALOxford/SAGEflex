"""Local parameter sweeps over ordinary training and evaluation runs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import hashlib
import itertools
import json
import multiprocessing
import os
from pathlib import Path
from statistics import mean, median, pstdev
import tempfile
from typing import Any, Literal, TypeAlias, cast

import numpy as np

from sageflex.data.profile_manifest import resolve_config_data_path
from sageflex.algorithm_tools.configuration import ProjectImports
from .artifacts import (
    RunBundle,
    _identity_config_document,
    canonical_json,
    fingerprint_json,
    write_json_document,
)
from .provenance import _capture_config_local_modules

SWEEP_FORMAT_VERSION = "1.0.0"
Execution = Literal["sequential", "one-process-per-gpu"]
Aggregation = Literal["mean", "median"]
ConstraintMode = Literal["soft", "hard"]
FinalFitData = Literal["train_only", "train_plus_validation"]
TieBreak = Literal["candidate_id"]
JsonValue: TypeAlias = None | bool | int | float | str


@dataclass(frozen=True, slots=True)
class Grid:
    """Enumerate every declared value in a Cartesian grid."""

    values: tuple[JsonValue, ...]

    def to_document(self) -> dict[str, Any]:
        return {"type": "grid", "values": list(self.values)}


@dataclass(frozen=True, slots=True)
class Choice:
    """Sample one categorical value for each random candidate."""

    values: tuple[JsonValue, ...]

    def sample(self, rng: np.random.Generator) -> JsonValue:
        index = int(rng.integers(0, len(self.values)))
        return self.values[index]

    def to_document(self) -> dict[str, Any]:
        return {"type": "choice", "values": list(self.values)}


@dataclass(frozen=True, slots=True)
class Uniform:
    """Sample a continuous value uniformly from ``[low, high)``."""

    low: float
    high: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "low", float(self.low))
        object.__setattr__(self, "high", float(self.high))

    def sample(self, rng: np.random.Generator) -> float:
        return float(rng.uniform(self.low, self.high))

    def to_document(self) -> dict[str, Any]:
        return {"type": "uniform", "low": self.low, "high": self.high}


@dataclass(frozen=True, slots=True)
class LogUniform:
    """Sample a positive value uniformly in natural-log space."""

    low: float
    high: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "low", float(self.low))
        object.__setattr__(self, "high", float(self.high))

    def sample(self, rng: np.random.Generator) -> float:
        return float(np.exp(rng.uniform(np.log(self.low), np.log(self.high))))

    def to_document(self) -> dict[str, Any]:
        return {"type": "log_uniform", "low": self.low, "high": self.high}


@dataclass(frozen=True, slots=True)
class IntUniform:
    """Sample an integer uniformly from the inclusive declared bounds."""

    low: int
    high: int

    def sample(self, rng: np.random.Generator) -> int:
        return int(rng.integers(self.low, self.high, endpoint=True))

    def to_document(self) -> dict[str, Any]:
        return {"type": "int_uniform", "low": self.low, "high": self.high}


RandomDistribution: TypeAlias = Choice | Uniform | LogUniform | IntUniform
ParameterDistribution: TypeAlias = Grid | RandomDistribution


@dataclass(frozen=True, slots=True)
class SweepSpec:
    """Complete immutable intent for one local sweep."""

    base_config_path: str
    parameters: Mapping[str, ParameterDistribution]
    train_seeds: tuple[int, ...]
    seed_aggregation: Aggregation
    candidate_count: int
    sampler_seed: int
    execution: Execution
    gpu_devices: tuple[int, ...] = ()
    compilation_signature: str | None = None
    final_fit_data: FinalFitData = "train_only"
    tie_break: TieBreak = "candidate_id"
    constraint_mode: ConstraintMode | None = None
    feasibility_tolerance: float | None = None
    num_parallel_seeds: int = 1

    def __post_init__(self) -> None:
        if self.constraint_mode == "hard":
            object.__setattr__(
                self, "feasibility_tolerance", float(self.feasibility_tolerance)
            )
        ordered_parameters = {
            path: self.parameters[path] for path in sorted(self.parameters)
        }
        object.__setattr__(self, "parameters", ordered_parameters)

    @property
    def strategy(self) -> Literal["grid", "random"]:
        return (
            "grid"
            if all(isinstance(value, Grid) for value in self.parameters.values())
            else "random"
        )

    @property
    def validation_objective(self) -> str:
        if self.constraint_mode == "soft":
            return "validation/episode_return_mean"
        return "validation/economic_cost_mean"

    @property
    def direction(self) -> Literal["minimize", "maximize"]:
        return "maximize" if self.constraint_mode == "soft" else "minimize"

    def to_document(self) -> dict[str, Any]:
        return {
            "base_config_path": self.base_config_path,
            "parameters": {
                path: distribution.to_document()
                for path, distribution in self.parameters.items()
            },
            "train_seeds": list(self.train_seeds),
            "num_parallel_seeds": self.num_parallel_seeds,
            "constraint_mode": self.constraint_mode,
            "feasibility_tolerance": self.feasibility_tolerance,
            "validation_objective": self.validation_objective,
            "seed_aggregation": self.seed_aggregation,
            "direction": self.direction,
            "candidate_count": self.candidate_count,
            "sampler_seed": self.sampler_seed,
            "execution": self.execution,
            "gpu_devices": list(self.gpu_devices),
            "compilation_signature": self.compilation_signature,
            "final_fit_data": self.final_fit_data,
            "tie_break": self.tie_break,
        }


@dataclass(frozen=True, slots=True)
class ChildRunResult:
    """Validation-only result returned by the ordinary child-run callback."""

    run_directory: str
    validation_value: float
    normalized_constraint_violation: float
    feasible: bool | None
    run_identity: str
    dataset_fingerprint: str
    config_fingerprint: str
    candidate_config_fingerprint: str
    base_config_fingerprint: str
    compilation_signature: str | None = None


@dataclass(frozen=True, slots=True)
class SweepSelection:
    """Validation-selected candidate returned by ``sageflex.sweep``.

    Attributes
    ----------
    sweep_id, candidate_id : str
        Recorded sweep and selected candidate identifiers.
    overrides : mapping of str to JSON scalar
        Hyperparameters applied to the base configuration.
    constraint_mode : {'soft', 'hard'}
        Selection convention derived from the base algorithm.
    aggregate_validation_value : float
        Across-training-seed validation return for soft mode or cost for hard
        mode, using the sweep's mean/median rule.
    aggregate_normalized_constraint_violation : float
        Candidate's recorded normalized violation used in selection.
    feasible : bool or None
        Hard-mode feasibility under the declared tolerance; ``None`` in soft mode.
    final_run_directory : str or None
        First completed final-fit run directory when final fitting was requested.
        Full per-seed results remain in the sweep files.
    """

    sweep_id: str
    candidate_id: str
    overrides: Mapping[str, JsonValue]
    constraint_mode: ConstraintMode
    aggregate_validation_value: float
    aggregate_normalized_constraint_violation: float
    feasible: bool | None
    final_run_directory: str | None


@dataclass(frozen=True, slots=True)
class _Candidate:
    candidate_id: str
    index: int
    overrides: dict[str, JsonValue]


def _candidate_id(sweep_id: str, index: int, overrides: Mapping[str, Any]) -> str:
    digest = fingerprint_json(
        {"sweep_id": sweep_id, "index": index, "overrides": overrides}
    )
    return f"candidate-{index:04d}-{digest[:12]}"


def _generate_candidates(
    spec: SweepSpec,
    sweep_id: str,
) -> tuple[tuple[_Candidate, ...], dict[str, Any]]:
    if spec.strategy == "grid":
        paths = tuple(spec.parameters)
        grid_distributions = cast(tuple[Grid, ...], tuple(spec.parameters.values()))
        value_axes = tuple(value.values for value in grid_distributions)
        assignments = tuple(itertools.product(*value_axes))
        if len(assignments) != spec.candidate_count:
            raise ValueError(
                "Grid candidate_count must equal the Cartesian product size "
                f"{len(assignments)}."
            )
        overrides = tuple(
            {path: value for path, value in zip(paths, values, strict=True)}
            for values in assignments
        )
        sampler = {
            "strategy": "grid",
            "seed": spec.sampler_seed,
            "next_candidate_index": spec.candidate_count,
        }
    else:
        rng = np.random.default_rng(spec.sampler_seed)
        initial_state = deepcopy(rng.bit_generator.state)
        random_distributions = cast(
            Mapping[str, RandomDistribution],
            spec.parameters,
        ).items()
        overrides = tuple(
            {
                path: distribution.sample(rng)
                for path, distribution in random_distributions
            }
            for _ in range(spec.candidate_count)
        )
        sampler = {
            "strategy": "random",
            "seed": spec.sampler_seed,
            "initial_state": initial_state,
            "final_state": deepcopy(rng.bit_generator.state),
            "next_candidate_index": spec.candidate_count,
        }

    candidates = tuple(
        _Candidate(
            candidate_id=_candidate_id(sweep_id, index, values),
            index=index,
            overrides=values,
        )
        for index, values in enumerate(overrides)
    )
    sampler["candidate_ids"] = [candidate.candidate_id for candidate in candidates]
    canonical_json(sampler)
    return candidates, sampler


def _child_id(candidate_id: str, seed: int) -> str:
    return f"{candidate_id}-seed-{seed}"


def _candidate_summaries(
    candidates: Sequence[_Candidate],
    spec: SweepSpec,
    child_records: Mapping[str, dict[str, Any]],
    sweep_id: str,
) -> tuple[dict[str, Any], ...]:
    summaries: list[dict[str, Any]] = []
    aggregate = mean if spec.seed_aggregation == "mean" else median
    for candidate in candidates:
        records = tuple(
            child_records[_child_id(candidate.candidate_id, seed)]
            for seed in spec.train_seeds
        )
        values = tuple(float(record["validation_value"]) for record in records)
        violations = tuple(
            float(record["normalized_constraint_violation"]) for record in records
        )
        signatures = sorted({record["compilation_signature"] for record in records})
        candidate_config_fingerprints = {
            record["candidate_config_fingerprint"] for record in records
        }
        if len(candidate_config_fingerprints) > 1:
            raise ValueError(
                f"Candidate {candidate.candidate_id} reported inconsistent "
                "resolved configs across seeds."
            )
        candidate_config_fingerprint = next(
            iter(candidate_config_fingerprints),
            None,
        )
        config_fingerprints = sorted(
            {record["config_fingerprint"] for record in records}
        )
        summaries.append(
            {
                "sweep_id": sweep_id,
                "candidate_id": candidate.candidate_id,
                "candidate_index": candidate.index,
                "overrides": candidate.overrides,
                "status": "eligible",
                "successful_seeds": [record["seed"] for record in records],
                "validation_objective": spec.validation_objective,
                "seed_aggregation": spec.seed_aggregation,
                "aggregate_validation_value": float(aggregate(values)),
                "aggregate_normalized_constraint_violation": (
                    float(max(violations))
                    if spec.constraint_mode == "hard"
                    else float(aggregate(violations))
                ),
                "feasible": (
                    all(record["feasible"] for record in records)
                    if spec.constraint_mode == "hard"
                    else None
                ),
                "compilation_signatures": signatures,
                "config_fingerprints": config_fingerprints,
                "candidate_config_fingerprint": candidate_config_fingerprint,
                "base_config_fingerprint": records[0]["base_config_fingerprint"],
                "selected": False,
            }
        )
    return tuple(summaries)


def _select_summary(
    summaries: Sequence[dict[str, Any]],
    spec: SweepSpec,
) -> dict[str, Any]:
    if spec.constraint_mode == "soft":
        key = lambda summary: (
            -summary["aggregate_validation_value"],
            summary["candidate_id"],
        )
    else:

        def key(summary):
            if summary["feasible"]:
                return (
                    0,
                    summary["aggregate_validation_value"],
                    summary["aggregate_normalized_constraint_violation"],
                    summary["candidate_id"],
                )
            return (
                1,
                summary["aggregate_normalized_constraint_violation"],
                summary["aggregate_validation_value"],
                summary["candidate_id"],
            )

    return min(summaries, key=key)


def _selection_from_document(document: Mapping[str, Any]) -> SweepSelection:
    return SweepSelection(
        sweep_id=document["sweep_id"],
        candidate_id=document["candidate_id"],
        overrides=document["overrides"],
        constraint_mode=document["constraint_mode"],
        aggregate_validation_value=float(document["aggregate_validation_value"]),
        aggregate_normalized_constraint_violation=float(
            document["aggregate_normalized_constraint_violation"]
        ),
        feasible=document["feasible"],
        final_run_directory=document.get("final_run_directory"),
    )


def load_sweep_spec(path: str | Path) -> SweepSpec:
    """Load a sweep and derive its selection protocol from the base algorithm."""
    source = Path(path).resolve()
    module = ProjectImports(source.parent).load_config(source)
    sweep: SweepSpec = module.sweep
    if sweep.constraint_mode is not None or sweep.feasibility_tolerance is not None:
        raise ValueError(
            "SweepSpec constraint_mode and feasibility_tolerance are derived "
            "from its base config; remove them from the sweep file."
        )
    base = Path(sweep.base_config_path)
    base = (source.parent / base).resolve()
    from sageflex.algorithm_tools.configuration import load_config

    base_config = load_config(str(base))
    return replace(
        sweep,
        base_config_path=str(base),
        constraint_mode=base_config.constraint_mode,
        feasibility_tolerance=base_config.feasibility_tolerance,
    )


def run_sweep_file(
    spec_path, *, output_directory=None, final_evaluation=True
) -> SweepSelection:
    """Load a Python sweep and run it in a new output directory."""
    source = Path(spec_path).resolve()
    spec = load_sweep_spec(source)
    if output_directory is None:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        output_directory = Path("sweeps") / f"{timestamp}_{source.stem}"
    selection = run_sweep(output_directory, spec, final_evaluation=final_evaluation)
    print(
        f"Sweep completed | candidate={selection.candidate_id} | validation={selection.aggregate_validation_value:.6g}"
    )
    print(f"Sweep bundle: {output_directory}")
    return selection


def run_sweep(
    output_directory: str | Path, spec: SweepSpec, *, final_evaluation: bool = True
) -> SweepSelection:
    """Train candidates, select on validation, then optionally fit and test."""
    output = Path(output_directory).resolve()
    output.mkdir(parents=True)
    identity = {
        "format_version": SWEEP_FORMAT_VERSION,
        "base_config_sha256": hashlib.sha256(
            Path(spec.base_config_path).read_bytes()
        ).hexdigest(),
        "spec": spec.to_document(),
        "context_identity": _sweep_source_and_dataset(spec),
    }
    sweep_id = fingerprint_json(identity)
    candidates, sampler = _generate_candidates(spec, sweep_id)
    write_json_document(
        output / "sweep.json", {**identity, "sweep_id": sweep_id, "sampler": sampler}
    )
    children = _train_candidates(output, spec, candidates, sweep_id)
    summaries = list(_candidate_summaries(candidates, spec, children, sweep_id))
    selected = _select_summary(summaries, spec)
    for summary in summaries:
        summary["selected"] = summary["candidate_id"] == selected["candidate_id"]
    _write_jsonl(output / "candidates.jsonl", summaries)
    first_child = children[
        _child_id(selected["candidate_id"], selected["successful_seeds"][0])
    ]
    selection = {
        **selected,
        "format_version": SWEEP_FORMAT_VERSION,
        "locked": True,
        "constraint_mode": spec.constraint_mode,
        "feasibility_tolerance": spec.feasibility_tolerance,
        "direction": spec.direction,
        "tie_break": spec.tie_break,
        "dataset_fingerprint": first_child["dataset_fingerprint"],
        "final_status": "not_requested",
        "final_run_directory": None,
    }
    write_json_document(output / "selection.json", selection)
    if final_evaluation:
        selection["final_run_directory"] = str(
            _fit_and_evaluate(output, spec, selection)
        )
        selection["final_status"] = "completed"
        write_json_document(output / "selection.json", selection)
    _write_compilation_report(output)
    return _selection_from_document(selection)


def _train_candidates(output, spec, candidates, sweep_id):
    """Run each distinct parameter/seed pair once; record every candidate."""
    records = {}
    unique_candidates = {}
    for candidate in candidates:
        unique_candidates.setdefault(canonical_json(candidate.overrides), candidate)
    completed = {}
    with ExitStack() as workers:
        executors = tuple(
            workers.enter_context(
                ProcessPoolExecutor(
                    max_workers=1,
                    mp_context=multiprocessing.get_context("spawn"),
                    initializer=_set_visible_gpu,
                    initargs=(device,),
                )
            )
            for device in (
                spec.gpu_devices if spec.execution == "one-process-per-gpu" else ()
            )
        )
        submitted = {}
        group_index = 0
        for key, candidate in unique_candidates.items():
            for offset in range(0, len(spec.train_seeds), spec.num_parallel_seeds):
                seeds = spec.train_seeds[offset : offset + spec.num_parallel_seeds]
                device = (
                    spec.gpu_devices[group_index % len(executors)]
                    if executors
                    else None
                )
                args = (output, spec, candidate.overrides, seeds, device)
                if executors:
                    future = executors[group_index % len(executors)].submit(
                        _train_seed_group, *args
                    )
                    submitted[future] = (key, seeds, device)
                else:
                    for seed, child in zip(
                        seeds, _train_seed_group(*args), strict=True
                    ):
                        completed[key, seed] = (child, device)
                group_index += 1
        for future in as_completed(submitted):
            key, seeds, device = submitted[future]
            for seed, child in zip(seeds, future.result(), strict=True):
                completed[key, seed] = (child, device)
    for candidate in candidates:
        key = canonical_json(candidate.overrides)
        for seed in spec.train_seeds:
            child, device = completed[key, seed]
            record = {
                "sweep_id": sweep_id,
                "child_id": _child_id(candidate.candidate_id, seed),
                "candidate_id": candidate.candidate_id,
                "seed": seed,
                "device": device,
                "overrides": candidate.overrides,
                "constraint_mode": spec.constraint_mode,
                "feasibility_tolerance": spec.feasibility_tolerance,
                "status": "completed",
                "validation_objective": spec.validation_objective,
                **asdict(child),
            }
            records[record["child_id"]] = record
    _write_jsonl(output / "child_runs.jsonl", tuple(records.values()))
    return records


def _sweep_source_and_dataset(spec):
    """Record reproducible sweep inputs without building a learner or controller."""
    from sageflex.algorithm_tools.configuration import load_config
    from sageflex.data.profile_cache import (
        load_cached_profile_data,
        _close_compact_memmaps,
    )
    from sageflex.data.providers import BaseEpisodeProvider
    from sageflex.data.assignments import build_profile_requirements
    from sageflex.networks.profiles import build_network_profile_requirements
    from .provenance import capture_source_provenance, resolved_config_document

    path = Path(spec.base_config_path).resolve()
    config = load_config(path)
    base_config = _identity_config_document(resolved_config_document(config))
    base_config.pop("seed")
    for parameter in spec.parameters:
        _remove_sweep_path(base_config, _normalise_override_path(parameter))
    requirements = (
        *build_profile_requirements(
            config.agent_configs,
            config.environment.device_specs,
            config.environment.agent_spec,
        ),
        *build_network_profile_requirements(config, config.environment),
    )
    assignments = {
        **config.profile_assignments,
        "path": str(resolve_config_data_path(config.data_path, config_path=path)),
    }
    cached = load_cached_profile_data(
        agent_configs=config.agent_configs,
        profile_assignments=assignments,
        profile_requirements=requirements,
        episode_length=config.episode_length,
    )
    try:
        identity = cached["dataset_identity"]
        splits = BaseEpisodeProvider.build_split_epoch_blocks(
            num_episode_blocks=len(cached["profile_data"].timeline)
            // config.episode_length,
            test_fraction=config.test_fraction,
            validation_fraction=config.validation_fraction,
        )
        dataset = {
            "release_id": identity.dataset_id,
            "content_digest": identity.content_sha256,
            "portable": identity.portable,
            "split_episode_ids": {
                name: list(map(int, ids)) for name, ids in splits.items()
            },
        }
    finally:
        _close_compact_memmaps(cached["profile_data"].signals)
    source, _, _ = capture_source_provenance(
        Path(__file__).resolve().parents[3], {}, config_path=path
    )
    return {
        "source": source.to_document(),
        "parent_lock": {
            "base_resolved_config": base_config,
            "base_resolved_config_fingerprint": fingerprint_json(base_config),
            "dataset": dataset,
            "dataset_fingerprint": fingerprint_json(dataset),
        },
    }


def _set_visible_gpu(device: int) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(device)


def _train_seed_group(sweep_directory, spec, overrides, seeds, device):
    from sageflex.algorithm_tools.configuration import load_config
    from sageflex.algorithm_tools.training import run_seed_training

    planned = []
    for seed in seeds:
        path = _write_generated_config(
            sweep_directory,
            Path(spec.base_config_path),
            overrides,
            seed,
            stage="selection",
            candidate_id=None,
        )
        config = load_config(path)
        planned.append((config, path, sweep_directory / "runs" / path.stem))
    run_seed_training(
        tuple(config for config, _, _ in planned),
        output_directories=tuple(directory for _, _, directory in planned),
        sweep_id=_read_json(sweep_directory / "sweep.json")["sweep_id"],
        data_path=resolve_config_data_path(
            planned[0][0].data_path, config_path=spec.base_config_path
        ),
    )
    bundles = tuple(RunBundle.open(directory) for _, _, directory in planned)
    results = []
    paths = tuple(_normalise_override_path(path) for path in spec.parameters)
    for seed, (_, _, directory), bundle in zip(seeds, planned, bundles, strict=True):
        selection = _read_json(directory / "selection.json")
        candidate_fingerprint, base_fingerprint = _sweep_config_fingerprints(
            directory, training_seed=seed, sweep_paths=paths
        )
        results.append(
            ChildRunResult(
                run_directory=str(directory),
                validation_value=selection["score"],
                normalized_constraint_violation=selection[
                    "normalized_constraint_violation"
                ],
                feasible=selection.get("feasible"),
                run_identity=bundle.identity.fingerprint,
                dataset_fingerprint=bundle.identity.dataset_fingerprint,
                config_fingerprint=bundle.identity.config_fingerprint,
                candidate_config_fingerprint=candidate_fingerprint,
                base_config_fingerprint=base_fingerprint,
                compilation_signature=spec.compilation_signature
                or _compilation_signature(directory),
            )
        )
    return tuple(results)


def _fit_and_evaluate(output, spec, selection):
    from sageflex.algorithm_tools.configuration import load_config
    from sageflex.algorithm_tools.training import run_seed_training
    from sageflex.evaluation.runs import run_evaluation

    selected_runs = _selected_child_runs(output, selection["candidate_id"])
    splits = _read_json(selected_runs[0] / "dataset.json")["dataset"][
        "split_episode_ids"
    ]
    if spec.final_fit_data == "train_plus_validation":
        splits = {
            "train": [*splits["train"], *splits["validation"]],
            "validation": [],
            "test": splits["test"],
        }
    planned = []
    for seed in spec.train_seeds:
        path = _write_generated_config(
            output,
            Path(spec.base_config_path),
            selection["overrides"],
            seed,
            stage="final_fit",
            candidate_id=selection["candidate_id"],
            final_fit_data=spec.final_fit_data,
        )
        planned.append((load_config(path), path, output / "final_runs" / path.stem))
    bundles = []
    for offset in range(0, len(planned), spec.num_parallel_seeds):
        group = planned[offset : offset + spec.num_parallel_seeds]
        run_seed_training(
            tuple(config for config, _, _ in group),
            output_directories=tuple(directory for _, _, directory in group),
            sweep_id=selection["sweep_id"],
            saved_split_episode_ids=splits,
            data_path=resolve_config_data_path(
                group[0][0].data_path, config_path=spec.base_config_path
            ),
        )
        bundles.extend(RunBundle.open(directory) for _, _, directory in group)
    reports = []
    for seed, (_, _, directory), bundle in zip(
        spec.train_seeds, planned, bundles, strict=True
    ):
        evaluation = run_evaluation(directory)
        reports.append(
            {
                "run_directory": str(directory),
                "run_identity": bundle.identity.fingerprint,
                "training_seed": seed,
                "evaluation_report": str(directory / "evaluation.json"),
                "episode_count": evaluation.aggregate.episode_count,
                "economic_cost_mean": evaluation.aggregate.economic_cost_mean,
            }
        )
    costs = [report["economic_cost_mean"] for report in reports]
    write_json_document(
        output / "final_evaluations.json",
        {
            "schema_version": "1.0.0",
            "sweep_id": selection["sweep_id"],
            "candidate_id": selection["candidate_id"],
            "test_opened_after_selection_lock": True,
            "final_fit": {
                "training_seeds": list(spec.train_seeds),
                "data_policy": spec.final_fit_data,
                "validation_fraction": planned[0][0].validation_fraction,
                "split_episode_ids": splits,
            },
            "aggregate": {
                "run_count": len(costs),
                "economic_cost_mean": mean(costs),
                "economic_cost_std": pstdev(costs),
            },
            "runs": reports,
        },
    )
    return planned[0][2]


def _write_jsonl(path, documents):
    path.write_bytes(
        b"".join(canonical_json(document) + b"\n" for document in documents)
    )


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
    from sageflex.algorithm_tools.configuration import _load_config_source

    base_config_path = base_config_path.resolve()
    # Load local imports so their source is included with the generated config.
    _load_config_source(str(base_config_path))
    assignments = [
        (_normalise_override_path(path), value)
        for path, value in sorted(overrides.items())
    ]
    child_key = fingerprint_json({"overrides": dict(overrides), "seed": seed})[:16]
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
                if (stage == "final_fit" and final_fit_data == "train_plus_validation")
                else ()
            ),
            f"config['runs_directory'] = {str(runs_directory)!r}",
            f"config['run_name'] = {stem!r}",
            "",
        )
    )
    config_text = "\n".join(lines)
    config_directory.mkdir(parents=True, exist_ok=True)
    local_sources = _capture_config_local_modules(
        base_config_path,
        source_root=base_config_path.parent,
    )
    for relative_path, source_bytes in sorted(local_sources.items()):
        destination = config_directory / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            # Concurrent seed workers can import the same local source file.
            _atomic_write_bytes(destination, source_bytes)
    _atomic_write_bytes(config_path, config_text.encode("utf-8"))
    return config_path


def _normalise_override_path(path: str) -> tuple[str, ...]:
    parts = tuple(path.split("."))
    if parts[0] == "algorithm":
        parts = parts[1:]
    return parts


def _assignment_line(path: tuple[str, ...], value: JsonValue) -> str:
    target = "config" + "".join(f"[{name!r}]" for name in path)
    return f"{target} = {value!r}"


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
                "default_matmul_precision": jax_runtime["default_matmul_precision"],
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
    for line in (
        (sweep_directory / "child_runs.jsonl").read_text(encoding="utf-8").splitlines()
    ):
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
    for line in (
        (sweep_directory / "child_runs.jsonl").read_text(encoding="utf-8").splitlines()
    ):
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
        group["compile_seconds"].append(float(metadata["details"]["compile_seconds"]))
        group["steady_seconds"].append(float(metadata["details"]["steady_seconds"]))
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


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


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
