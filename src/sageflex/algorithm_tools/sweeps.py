"""Local parameter sweeps over ordinary training and evaluation runs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
import hashlib
import itertools
import json
import multiprocessing
import os
from pathlib import Path
from statistics import mean, median, pstdev
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, cast

import numpy as np

from sageflex.data.profile_manifest import resolve_config_data_path
from sageflex.project import owning_project, project_root, source_root
from sageflex.algorithm_tools.configuration import (
    ProjectImports, config_source, load_config, snapshot_config,
)
from sageflex.algorithms.config import BaseTrainingConfig, SelectionCriterion
from sageflex.evaluation.validation import validation_rank
from .artifacts import (
    RunBundle,
    _identity_config_document,
    _portable_dataset_document,
    canonical_json,
    fingerprint_json,
    write_json_document,
)

if TYPE_CHECKING:
    from sageflex.evaluation.policy import EvaluationResult

SWEEP_FORMAT_VERSION = "1.1.0"
Execution = Literal["sequential", "one-process-per-gpu"]
Aggregation = Literal["mean", "median"]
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
    """Tune an editable configuration or a Python configuration file."""

    base_config_path: str | None = field(default=None, kw_only=True)
    base_config: BaseTrainingConfig | None = field(default=None, kw_only=True)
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
    num_parallel_seeds: int = 1

    def __post_init__(self) -> None:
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
    def selection_criterion(self) -> SelectionCriterion | None:
        return self.base_config.selection_criterion if self.base_config is not None else None

    @property
    def feasibility_tolerance(self) -> float | None:
        return self.base_config.feasibility_tolerance if self.base_config is not None else None

    @property
    def validation_objective(self) -> str:
        if self.selection_criterion == "reward":
            return "validation/episode_return_mean"
        return "validation/economic_cost_mean"

    @property
    def direction(self) -> Literal["minimize", "maximize"]:
        return "maximize" if self.selection_criterion == "reward" else "minimize"

    def to_document(self) -> dict[str, Any]:
        return {
            "base_config_path": self.base_config_path,
            "parameters": {
                path: distribution.to_document()
                for path, distribution in self.parameters.items()
            },
            "train_seeds": list(self.train_seeds),
            "num_parallel_seeds": self.num_parallel_seeds,
            "selection_criterion": self.selection_criterion,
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
class SweepTestResult:
    """Final evaluations by training seed and cost statistics across runs.

    Each entry in ``by_seed`` is the full ``EvaluationResult`` for one trained
    policy. ``economic_cost_mean`` and ``economic_cost_std`` give the mean and
    population standard deviation of the per-run mean costs.
    """

    by_seed: Mapping[int, EvaluationResult]
    economic_cost_mean: float
    economic_cost_std: float


@dataclass(frozen=True, slots=True)
class SweepSelection:
    """Validation-selected candidate returned by ``sageflex.sweep``.

    Attributes
    ----------
    sweep_id, candidate_id : str
        Recorded sweep and selected candidate identifiers.
    overrides : mapping of str to JSON scalar
        Hyperparameters applied to the base configuration.
    selection_criterion : {'reward', 'constraint'}
        Validation ranking from the base configuration.
    aggregate_validation_value : float
        Validation return or economic cost aggregated across training seeds
        using the sweep's mean or median rule.
    aggregate_normalized_constraint_violation : float
        Candidate's recorded normalized violation used in selection.
    feasible : bool or None
        Feasibility across training seeds, or ``None`` for reward selection.
    final_run_directory : str or None
        First completed final-fit run directory when final fitting was requested.
    test : SweepTestResult or None
        Test metrics for the final fits, or ``None`` if final evaluation was skipped.
        ``test.by_seed[seed]`` is the full ``EvaluationResult`` for that training seed.
    """

    sweep_id: str
    candidate_id: str
    overrides: Mapping[str, JsonValue]
    selection_criterion: SelectionCriterion
    aggregate_validation_value: float
    aggregate_normalized_constraint_violation: float
    feasible: bool | None
    final_run_directory: str | None
    test: SweepTestResult | None = None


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
                    if spec.selection_criterion == "constraint"
                    else float(aggregate(violations))
                ),
                "feasible": (
                    all(record["feasible"] for record in records)
                    if spec.selection_criterion == "constraint"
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
    def key(summary):
        rank = validation_rank(
            spec.selection_criterion,
            summary["aggregate_validation_value"],
            summary["aggregate_normalized_constraint_violation"],
            summary["feasible"],
        )
        return (*rank, summary["candidate_id"])

    return min(summaries, key=key)


def _selection_from_document(
    document: Mapping[str, Any], test: SweepTestResult | None
) -> SweepSelection:
    return SweepSelection(
        sweep_id=document["sweep_id"],
        candidate_id=document["candidate_id"],
        overrides=document["overrides"],
        selection_criterion=document["selection_criterion"],
        aggregate_validation_value=float(document["aggregate_validation_value"]),
        aggregate_normalized_constraint_violation=float(
            document["aggregate_normalized_constraint_violation"]
        ),
        feasible=document["feasible"],
        final_run_directory=document.get("final_run_directory"),
        test=test,
    )


def load_sweep_spec(path: str | Path | SweepSpec) -> SweepSpec:
    """Load a sweep and its base validation configuration."""
    if isinstance(path, SweepSpec):
        base_directory = Path.cwd()
        sweep = path
    else:
        source = Path(path).resolve()
        base_directory = source.parent
        sweep = ProjectImports(source_root(source)).load_config(source).sweep
    if sweep.base_config is not None:
        base_config = snapshot_config(sweep.base_config)
    else:
        base = (base_directory / sweep.base_config_path).resolve()
        if not isinstance(path, SweepSpec) and owning_project(base_directory) != owning_project(base.parent):
            raise ValueError("The sweep and its base configuration must belong to the same project.")
        base_config = load_config(base)
    return replace(
        sweep,
        base_config=base_config,
        base_config_path=base_config.config_source_path,
    )


def run_sweep_file(
    spec_path, *, output_directory=None, final_evaluation=True, test_data_path=None
) -> SweepSelection:
    """Load a Python sweep and run it in a new output directory."""
    spec = load_sweep_spec(spec_path)
    if output_directory is None:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        source = spec.base_config_path if isinstance(spec_path, SweepSpec) else spec_path
        name = Path(source).stem if source else spec.base_config.algorithm_name
        output_directory = project_root(source) / "results/runs" / f"{timestamp}_{name}_sweep"
    return run_sweep(
        output_directory, spec, final_evaluation=final_evaluation, test_data_path=test_data_path
    )


def run_sweep(
    output_directory: str | Path, spec: SweepSpec, *, final_evaluation: bool = True,
    test_data_path: str | Path | None = None,
) -> SweepSelection:
    """Train candidates, select on validation, then optionally fit and test."""
    if final_evaluation and test_data_path is None:
        raise ValueError("Supply test_data_path for final evaluation or set final_evaluation=False.")
    if spec.selection_criterion is None:
        spec = load_sweep_spec(spec)
    if spec.base_config.selection_strategy != "validation":
        raise ValueError("Sweeps require selection_strategy='validation' in the base config.")
    for path in spec.parameters:
        if _normalise_override_path(path)[0] in {
            "selection_strategy", "selection_criterion", "feasibility_tolerance",
        }:
            raise ValueError("All sweep candidates must use the same validation ranking.")
    project = owning_project(project_root(spec.base_config_path))
    output = ((project or Path.cwd()) / output_directory).resolve()
    if owning_project(output) != project:
        raise ValueError("The base configuration and sweep output must belong to the same project.")
    output.mkdir(parents=True)
    from .provenance import resolved_config_document

    resolved = resolved_config_document(spec.base_config)
    base_source = config_source(spec.base_config, resolved).encode("utf-8")
    (output / "config.py").write_bytes(base_source)
    write_json_document(output / "resolved_config.json", {"config": resolved})
    identity = {
        "format_version": SWEEP_FORMAT_VERSION,
        "base_config_sha256": hashlib.sha256(base_source).hexdigest(),
        "spec": spec.to_document(),
        "context_identity": _sweep_source_and_dataset(spec, resolved),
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
        "selection_criterion": spec.selection_criterion,
        "feasibility_tolerance": spec.feasibility_tolerance,
        "direction": spec.direction,
        "tie_break": spec.tie_break,
        "dataset_fingerprint": first_child["dataset_fingerprint"],
        "final_status": "not_requested",
        "final_run_directory": None,
    }
    write_json_document(output / "selection.json", selection)
    test = None
    if final_evaluation:
        directory, test = _fit_and_evaluate(output, spec, selection, test_data_path)
        selection["final_run_directory"] = str(directory)
        selection["final_status"] = "completed"
        write_json_document(output / "selection.json", selection)
    _write_compilation_report(output)
    selected_candidate = _selection_from_document(selection, test)
    print(
        f"Sweep completed | candidate={selected_candidate.candidate_id} | "
        f"validation={selected_candidate.aggregate_validation_value:.6g}"
    )
    print(f"Sweep bundle: {output}")
    return selected_candidate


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
        worker_spec = replace(spec, base_config=None)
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
                        _train_on_gpu, output, worker_spec, candidate.overrides,
                        seeds, device,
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
                "selection_criterion": spec.selection_criterion,
                "feasibility_tolerance": spec.feasibility_tolerance,
                "status": "completed",
                "validation_objective": spec.validation_objective,
                **asdict(child),
            }
            records[record["child_id"]] = record
    _write_jsonl(output / "child_runs.jsonl", tuple(records.values()))
    return records


def _sweep_source_and_dataset(spec, resolved):
    """Record reproducible sweep inputs without building a learner or controller."""
    from sageflex import build_episode_provider
    from .provenance import capture_source_provenance, dataset_provenance, to_json_value

    path = spec.base_config_path
    config = spec.base_config
    base_config = _seedless_scientific_config(resolved)
    paths = tuple(_normalise_override_path(parameter) for parameter in spec.parameters)
    # Remove nested sweep dimensions before compressing a large device list.
    nested = {keys[0] for keys in paths if len(keys) > 1}
    for field in nested:
        base_config[field] = to_json_value(getattr(config, field))
    for keys in paths:
        _remove_sweep_path(base_config, keys)
    for field in nested:
        base_config[field] = to_json_value(base_config[field], compact=True)
    provider = build_episode_provider(config, purpose="training", config_path=path)
    try:
        dataset = _portable_dataset_document(
            dataset_provenance(provider).to_document()
        )
    finally:
        provider.close()
    source, _ = capture_source_provenance(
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


def _train_on_gpu(output, spec, overrides, seeds, device):
    """Read the same editable base configuration used by the parent."""
    config = load_config(output / "config.py")
    return _train_seed_group(output, replace(spec, base_config=config), overrides, seeds, device)


def _train_seed_group(sweep_directory, spec, overrides, seeds, device):
    from sageflex.algorithm_tools.training import run_seed_training

    planned = [
        _child_config(spec.base_config, sweep_directory, overrides, seed)
        for seed in seeds
    ]
    sweep = _read_json(sweep_directory / "sweep.json")
    config = planned[0][0]
    run_seed_training(
        tuple(config for config, _ in planned),
        output_directories=tuple(directory for _, directory in planned),
        sweep_id=sweep["sweep_id"],
        # Workers reload the sweep copy. Relative profiles belong to the original project.
        data_path=resolve_config_data_path(
            config.data_path, config_path=spec.base_config_path
        ) if config.episode_provider_factory is None else None,
    )
    bundles = tuple(RunBundle.open(directory) for _, directory in planned)
    results = []
    base_fingerprint = sweep["context_identity"]["parent_lock"]["base_resolved_config_fingerprint"]
    for seed, (_, directory), bundle in zip(seeds, planned, bundles, strict=True):
        selection = _read_json(directory / "selection.json")
        settings = _read_json(directory / "resolved_config.json")["config"]
        candidate_fingerprint = fingerprint_json(
            _seedless_scientific_config(settings, training_seed=seed)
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


def _fit_and_evaluate(output, spec, selection, test_data_path):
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
        }
    base = spec.base_config if spec.base_config is not None else load_config(spec.base_config_path)
    planned = [
        _child_config(
            base, output, selection["overrides"], seed,
            candidate_id=selection["candidate_id"], final_fit_data=spec.final_fit_data,
        )
        for seed in spec.train_seeds
    ]
    bundles = []
    for offset in range(0, len(planned), spec.num_parallel_seeds):
        group = planned[offset : offset + spec.num_parallel_seeds]
        config = group[0][0]
        run_seed_training(
            tuple(config for config, _ in group),
            output_directories=tuple(directory for _, directory in group),
            sweep_id=selection["sweep_id"],
            saved_split_episode_ids=splits,
            data_path=resolve_config_data_path(
                config.data_path, config_path=spec.base_config_path
            ) if config.episode_provider_factory is None else None,
        )
        bundles.extend(RunBundle.open(directory) for _, directory in group)
    reports = []
    by_seed = {}
    for seed, (_, directory), bundle in zip(
        spec.train_seeds, planned, bundles, strict=True
    ):
        evaluation = run_evaluation(directory, data_path=test_data_path)
        by_seed[seed] = evaluation
        evaluation_id = _read_json(directory / "evaluation.json")["evaluation_id"]
        reports.append(
            {
                "run_directory": str(directory),
                "run_identity": bundle.identity.fingerprint,
                "training_seed": seed,
                "evaluation_report": str(directory / "evaluations" / f"{evaluation_id}.json"),
                "episode_count": evaluation.aggregate.episode_count,
                "economic_cost_mean": evaluation.aggregate.economic_cost_mean,
            }
        )
    costs = [report["economic_cost_mean"] for report in reports]
    test = SweepTestResult(
        by_seed=by_seed, economic_cost_mean=mean(costs), economic_cost_std=pstdev(costs)
    )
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
                "economic_cost_mean": test.economic_cost_mean,
                "economic_cost_std": test.economic_cost_std,
            },
            "runs": reports,
        },
    )
    return planned[0][1], test


def _write_jsonl(path, documents):
    path.write_bytes(
        b"".join(canonical_json(document) + b"\n" for document in documents)
    )


def _child_config(
    base: BaseTrainingConfig,
    output: Path,
    overrides: Mapping[str, JsonValue],
    seed: int,
    *,
    candidate_id: str | None = None,
    final_fit_data: FinalFitData = "train_only",
) -> tuple[BaseTrainingConfig, Path]:
    """Apply candidate settings to a private copy of the same experiment."""
    config = snapshot_config(base)
    for path, value in sorted(overrides.items()):
        field_name, *keys = _normalise_override_path(path)
        target = getattr(config, field_name)
        if not keys:
            setattr(config, field_name, value)
            continue
        for key in keys[:-1]:
            target = target[int(key) if isinstance(target, list) else key]
        target[int(keys[-1]) if isinstance(target, list) else keys[-1]] = value

    if candidate_id is None:
        child_key = fingerprint_json({"overrides": dict(overrides), "seed": seed})[:16]
        runs = output / "runs"
        name = f"child-{child_key}-seed-{seed}"
    else:
        runs = output / "final_runs"
        name = f"final-{candidate_id}-seed-{seed}"
        if final_fit_data == "train_plus_validation":
            config.validation_fraction = 0.0
            config.selection_strategy = "final"
            config.validation_seeds = ()
    config.seed = seed
    config.run_name = name
    return config, runs / name


def _normalise_override_path(path: str) -> tuple[str, ...]:
    parts = tuple(path.split("."))
    if parts[0] == "algorithm":
        parts = parts[1:]
    return parts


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
        "selection_criterion",
        "feasibility_tolerance",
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
    node = scientific_config
    for name in path[:-1]:
        child = node[int(name)] if isinstance(node, list) else node.get(name)
        if not isinstance(child, (dict, list)):
            # The shared RunIdentity intentionally omits operational fields.
            return
        node = child
    if isinstance(node, list):
        node[int(path[-1])] = None
    else:
        node.pop(path[-1], None)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))
