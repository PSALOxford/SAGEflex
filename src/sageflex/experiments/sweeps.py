"""Deterministic local sweeps over ordinary SAGEflex child runs."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
import hashlib
import itertools
import json
import math
import multiprocessing
import os
from pathlib import Path
import re
import tempfile
from statistics import mean, median
from types import MappingProxyType
from typing import Any, Literal, TypeAlias

import numpy as np

from .artifacts import (
    _fsync_directory,
    _jsonl_append_position,
    canonical_json,
    fingerprint_json,
    write_json_document,
)


SWEEP_FORMAT_VERSION = "1.0.0"
_DOTTED_PATH = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*\Z")

Execution = Literal["sequential", "one-process-per-gpu"]
Aggregation = Literal["mean", "median"]
ConstraintMode = Literal["soft", "hard"]
FinalFitData = Literal["train_only", "train_plus_validation"]
SeedTreatment = Literal["exclude"]
TieBreak = Literal["candidate_id"]
JsonValue: TypeAlias = None | bool | int | float | str


def _require_values(values: object, name: str) -> tuple[JsonValue, ...]:
    if type(values) is not tuple or not values:
        raise ValueError(f"{name} must be a non-empty tuple.")
    if any(type(value) not in {type(None), bool, int, float, str} for value in values):
        raise TypeError(f"{name} supports JSON scalar values only.")
    encoded = tuple(canonical_json(value) for value in values)
    if len(set(encoded)) != len(encoded):
        raise ValueError(f"{name} must not contain duplicate values.")
    return values


def _require_bound(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite real number.")
    numeric_value = float(value)
    if not math.isfinite(numeric_value):
        raise ValueError(f"{name} must be finite.")
    return numeric_value


def _require_integer(value: object, name: str) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be an integer.")
    return value


def _require_non_negative_integer(value: object, name: str) -> int:
    value = _require_integer(value, name)
    if value < 0:
        raise ValueError(f"{name} must be non-negative.")
    return value


@dataclass(frozen=True, slots=True)
class Grid:
    """Enumerate every declared value in a Cartesian grid."""

    values: tuple[JsonValue, ...]

    def __post_init__(self) -> None:
        _require_values(self.values, "Grid.values")

    def to_document(self) -> dict[str, Any]:
        return {"type": "grid", "values": list(self.values)}


@dataclass(frozen=True, slots=True)
class Choice:
    """Sample one categorical value for each random candidate."""

    values: tuple[JsonValue, ...]

    def __post_init__(self) -> None:
        _require_values(self.values, "Choice.values")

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
        low = _require_bound(self.low, "Uniform.low")
        high = _require_bound(self.high, "Uniform.high")
        if low >= high:
            raise ValueError("Uniform.low must be less than Uniform.high.")
        object.__setattr__(self, "low", low)
        object.__setattr__(self, "high", high)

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
        low = _require_bound(self.low, "LogUniform.low")
        high = _require_bound(self.high, "LogUniform.high")
        if low <= 0.0 or low >= high:
            raise ValueError(
                "LogUniform requires 0 < low < high."
            )
        object.__setattr__(self, "low", low)
        object.__setattr__(self, "high", high)

    def sample(self, rng: np.random.Generator) -> float:
        return float(np.exp(rng.uniform(np.log(self.low), np.log(self.high))))

    def to_document(self) -> dict[str, Any]:
        return {"type": "log_uniform", "low": self.low, "high": self.high}


@dataclass(frozen=True, slots=True)
class IntUniform:
    """Sample an integer uniformly from the inclusive declared bounds."""

    low: int
    high: int

    def __post_init__(self) -> None:
        low = _require_integer(self.low, "IntUniform.low")
        high = _require_integer(self.high, "IntUniform.high")
        if low > high:
            raise ValueError("IntUniform.low must not exceed IntUniform.high.")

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
    min_successful_seeds: int
    candidate_count: int
    sampler_seed: int
    execution: Execution
    gpu_devices: tuple[int, ...] = ()
    compilation_signature: str | None = None
    final_fit_data: FinalFitData = "train_only"
    failed_seed_treatment: SeedTreatment = "exclude"
    pruned_seed_treatment: SeedTreatment = "exclude"
    tie_break: TieBreak = "candidate_id"
    constraint_mode: ConstraintMode | None = None
    feasibility_tolerance: float | None = None

    def __post_init__(self) -> None:
        if (
            type(self.base_config_path) is not str
            or not self.base_config_path
            or self.base_config_path != self.base_config_path.strip()
        ):
            raise ValueError("base_config_path must be a non-empty exact string.")
        if not isinstance(self.parameters, Mapping) or not self.parameters:
            raise ValueError("parameters must be a non-empty mapping.")
        paths = tuple(self.parameters)
        if any(
            type(path) is not str or _DOTTED_PATH.fullmatch(path) is None
            for path in paths
        ):
            raise ValueError("Every parameter key must be an explicit dotted path.")
        if len(set(paths)) != len(paths):
            raise ValueError("Parameter paths must be unique.")
        distributions = tuple(self.parameters.values())
        if any(
            not isinstance(
                value, (Grid, Choice, Uniform, LogUniform, IntUniform)
            )
            for value in distributions
        ):
            raise TypeError("Every parameter value must be a sweep distribution.")
        grid_flags = tuple(isinstance(value, Grid) for value in distributions)
        if any(grid_flags) and not all(grid_flags):
            raise ValueError("Grid and random distributions cannot be mixed.")

        if type(self.train_seeds) is not tuple or not self.train_seeds:
            raise ValueError("train_seeds must be a non-empty tuple.")
        seeds = tuple(
            _require_non_negative_integer(seed, "train seed")
            for seed in self.train_seeds
        )
        if any(seed > 2**32 - 1 for seed in seeds):
            raise ValueError("train_seeds must contain integers in the uint32 range.")
        if len(set(seeds)) != len(seeds):
            raise ValueError("train_seeds must be unique.")
        if self.constraint_mode is None:
            if self.feasibility_tolerance is not None:
                raise ValueError(
                    "An unresolved sweep cannot declare feasibility_tolerance."
                )
        elif self.constraint_mode == "soft":
            if self.feasibility_tolerance is not None:
                raise ValueError(
                    "Soft sweeps do not accept feasibility_tolerance."
                )
        elif self.constraint_mode == "hard":
            tolerance = _require_bound(
                self.feasibility_tolerance,
                "feasibility_tolerance",
            )
            if tolerance < 0.0:
                raise ValueError("feasibility_tolerance must be non-negative.")
            object.__setattr__(self, "feasibility_tolerance", tolerance)
        else:
            raise ValueError("constraint_mode must be exactly 'soft' or 'hard'.")
        if self.seed_aggregation not in ("mean", "median"):
            raise ValueError("seed_aggregation must be 'mean' or 'median'.")
        minimum = _require_non_negative_integer(
            self.min_successful_seeds, "min_successful_seeds"
        )
        if minimum == 0 or minimum > len(seeds):
            raise ValueError(
                "min_successful_seeds must be in [1, len(train_seeds)]."
            )
        count = _require_non_negative_integer(
            self.candidate_count, "candidate_count"
        )
        if count == 0:
            raise ValueError("candidate_count must be positive.")
        _require_non_negative_integer(self.sampler_seed, "sampler_seed")
        if self.execution not in ("sequential", "one-process-per-gpu"):
            raise ValueError(
                "execution must be 'sequential' or 'one-process-per-gpu'."
            )
        if type(self.gpu_devices) is not tuple or any(
            type(device) is not int or device < 0 for device in self.gpu_devices
        ):
            raise ValueError("gpu_devices must be a tuple of non-negative integers.")
        if len(set(self.gpu_devices)) != len(self.gpu_devices):
            raise ValueError("gpu_devices must be unique.")
        if self.execution == "one-process-per-gpu" and not self.gpu_devices:
            raise ValueError("one-process-per-gpu requires at least one GPU device.")
        if self.execution == "sequential" and self.gpu_devices:
            raise ValueError("sequential execution does not accept gpu_devices.")
        if self.compilation_signature is not None and (
            type(self.compilation_signature) is not str
            or not self.compilation_signature
            or self.compilation_signature != self.compilation_signature.strip()
        ):
            raise ValueError("compilation_signature must be an exact non-empty string.")
        if self.final_fit_data not in ("train_only", "train_plus_validation"):
            raise ValueError(
                "final_fit_data must be 'train_only' or "
                "'train_plus_validation'."
            )
        if self.failed_seed_treatment != "exclude":
            raise ValueError("failed_seed_treatment must be 'exclude'.")
        if self.pruned_seed_treatment != "exclude":
            raise ValueError("pruned_seed_treatment must be 'exclude'.")
        if self.tie_break != "candidate_id":
            raise ValueError("tie_break must be 'candidate_id'.")

        ordered_parameters = {
            path: self.parameters[path] for path in sorted(paths)
        }
        object.__setattr__(
            self, "parameters", MappingProxyType(ordered_parameters)
        )

    @property
    def strategy(self) -> Literal["grid", "random"]:
        return (
            "grid"
            if all(isinstance(value, Grid) for value in self.parameters.values())
            else "random"
        )

    @property
    def validation_objective(self) -> str:
        if self.constraint_mode is None:
            raise ValueError("Sweep constraint protocol has not been resolved.")
        if self.constraint_mode == "soft":
            return "validation/episode_return_mean"
        return "validation/economic_cost_mean"

    @property
    def direction(self) -> Literal["minimize", "maximize"]:
        if self.constraint_mode is None:
            raise ValueError("Sweep constraint protocol has not been resolved.")
        return "maximize" if self.constraint_mode == "soft" else "minimize"

    def to_document(self) -> dict[str, Any]:
        return {
            "base_config_path": self.base_config_path,
            "parameters": {
                path: distribution.to_document()
                for path, distribution in self.parameters.items()
            },
            "train_seeds": list(self.train_seeds),
            "constraint_mode": self.constraint_mode,
            "feasibility_tolerance": self.feasibility_tolerance,
            "validation_objective": self.validation_objective,
            "seed_aggregation": self.seed_aggregation,
            "min_successful_seeds": self.min_successful_seeds,
            "direction": self.direction,
            "candidate_count": self.candidate_count,
            "sampler_seed": self.sampler_seed,
            "execution": self.execution,
            "gpu_devices": list(self.gpu_devices),
            "compilation_signature": self.compilation_signature,
            "final_fit_data": self.final_fit_data,
            "failed_seed_treatment": self.failed_seed_treatment,
            "pruned_seed_treatment": self.pruned_seed_treatment,
            "tie_break": self.tie_break,
        }


class PrunedChildRun(Exception):
    """Mark one candidate/seed as intentionally pruned before completion."""

    def __init__(self, reason: str) -> None:
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("A pruned child requires a non-empty reason.")
        self.reason = reason.strip()
        super().__init__(self.reason)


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
class FinalRunResult:
    """Ordinary final run opened only after validation selection is locked."""

    run_directory: str


@dataclass(frozen=True, slots=True)
class SweepSelection:
    """Locked validation-based candidate choice."""

    sweep_id: str
    candidate_id: str
    overrides: Mapping[str, JsonValue]
    constraint_mode: ConstraintMode
    aggregate_validation_value: float
    aggregate_normalized_constraint_violation: float
    feasible: bool | None
    final_run_directory: str | None


RunChild: TypeAlias = Callable[
    [str, Mapping[str, JsonValue], int, int | None], ChildRunResult
]
RunFinal: TypeAlias = Callable[
    [str, Mapping[str, JsonValue], str], FinalRunResult
]
ValidateCompletedChild: TypeAlias = Callable[[Mapping[str, Any]], None]


@dataclass(frozen=True, slots=True)
class _Candidate:
    candidate_id: str
    index: int
    overrides: dict[str, JsonValue]


@dataclass(frozen=True, slots=True)
class _ValidatedChild:
    run_directory: str
    validation_value: float
    normalized_constraint_violation: float
    feasible: bool | None
    compilation_signature: str
    run_identity: str
    dataset_fingerprint: str
    config_fingerprint: str
    candidate_config_fingerprint: str
    base_config_fingerprint: str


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
        grid_distributions = tuple(spec.parameters[path] for path in paths)
        if any(not isinstance(value, Grid) for value in grid_distributions):
            raise RuntimeError("Grid strategy contains a random distribution.")
        value_axes = tuple(value.values for value in grid_distributions)
        assignments = tuple(itertools.product(*value_axes))
        if len(assignments) != spec.candidate_count:
            raise ValueError(
                "Grid candidate_count must equal the Cartesian product size "
                f"{len(assignments)}."
            )
        overrides = tuple(
            {
                path: value
                for path, value in zip(paths, values, strict=True)
            }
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
        random_distributions = tuple(spec.parameters.items())
        if any(
            isinstance(distribution, Grid)
            for _, distribution in random_distributions
        ):
            raise RuntimeError("Random strategy contains a Grid distribution.")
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


def _read_json(path: Path) -> dict[str, Any]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON document: {path}") from error
    if not isinstance(document, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return document


def _complete_jsonl_bytes(path: Path) -> bytes:
    if not path.exists():
        return b""
    payload = path.read_bytes()
    return payload[: payload.rfind(b"\n") + 1]


def _read_jsonl(path: Path) -> tuple[dict[str, Any], ...]:
    records: list[dict[str, Any]] = []
    for raw_line in _complete_jsonl_bytes(path).splitlines():
        try:
            record = json.loads(raw_line)
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid complete JSONL record: {path}") from error
        if not isinstance(record, dict):
            raise ValueError(f"JSONL records must be objects: {path}")
        records.append(record)
    return tuple(records)


def _append_jsonl(path: Path, document: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "r+b" if path.exists() else "w+b"
    with path.open(mode) as stream:
        complete_length, last_line = _jsonl_append_position(stream)
        if last_line:
            try:
                previous = json.loads(last_line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid final complete JSONL record: {path}"
                ) from error
            if not isinstance(previous, dict):
                raise ValueError(f"JSONL records must be objects: {path}")
        stream.truncate(complete_length)
        stream.seek(complete_length)
        stream.write(canonical_json(dict(document)) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())


def _write_jsonl(path: Path, documents: Sequence[Mapping[str, Any]]) -> None:
    payload = b"".join(
        canonical_json(dict(document)) + b"\n" for document in documents
    )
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


def _set_visible_gpu(device: int) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(device)


def _validate_child_run_result(
    child_result: object,
    spec: SweepSpec,
) -> _ValidatedChild:
    if type(child_result) is not ChildRunResult:
        raise TypeError("run_child must return ChildRunResult.")
    run_directory = Path(child_result.run_directory)
    if not run_directory.is_dir():
        raise FileNotFoundError(
            f"Child run directory does not exist: {run_directory}"
        )
    validation_value = _require_bound(
        child_result.validation_value,
        "validation_value",
    )
    violation = _require_bound(
        child_result.normalized_constraint_violation,
        "normalized_constraint_violation",
    )
    if violation < 0.0:
        raise ValueError("normalized_constraint_violation must be non-negative.")
    if spec.constraint_mode == "soft":
        if child_result.feasible is not None:
            raise ValueError("Soft child results must set feasible=None.")
    else:
        expected_feasible = violation <= spec.feasibility_tolerance
        if (
            type(child_result.feasible) is not bool
            or child_result.feasible != expected_feasible
        ):
            raise ValueError(
                "Hard child feasible must match feasibility_tolerance."
            )
    signature = spec.compilation_signature or child_result.compilation_signature
    if type(signature) is not str or not signature or signature != signature.strip():
        raise ValueError(
            "Each child must provide one exact compilation signature."
        )
    if (
        spec.compilation_signature is not None
        and child_result.compilation_signature is not None
        and child_result.compilation_signature != spec.compilation_signature
    ):
        raise ValueError(
            "Child compilation signature does not match SweepSpec."
        )
    for name in (
        "run_identity",
        "dataset_fingerprint",
        "config_fingerprint",
        "candidate_config_fingerprint",
        "base_config_fingerprint",
    ):
        digest = getattr(child_result, name)
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError(f"Child {name} must be a lowercase SHA-256 digest.")
    return _ValidatedChild(
        run_directory=str(run_directory.resolve()),
        validation_value=validation_value,
        normalized_constraint_violation=violation,
        feasible=child_result.feasible,
        compilation_signature=signature,
        run_identity=child_result.run_identity,
        dataset_fingerprint=child_result.dataset_fingerprint,
        config_fingerprint=child_result.config_fingerprint,
        candidate_config_fingerprint=child_result.candidate_config_fingerprint,
        base_config_fingerprint=child_result.base_config_fingerprint,
    )


def _child_id(candidate_id: str, seed: int) -> str:
    return f"{candidate_id}-seed-{seed}"


def _child_tasks(
    candidates: Sequence[_Candidate],
    spec: SweepSpec,
    terminal_ids: set[str],
) -> tuple[tuple[int, _Candidate, int], ...]:
    tasks: list[tuple[int, _Candidate, int]] = []
    run_indices: dict[bytes, int] = {}
    for candidate, seed in itertools.product(candidates, spec.train_seeds):
        run_key = canonical_json({"overrides": candidate.overrides, "seed": seed})
        # Give each distinct run one round-robin slot. Resolve every slot
        # before filtering completed candidates so resume keeps its worker.
        run_index = run_indices.setdefault(run_key, len(run_indices))
        if _child_id(candidate.candidate_id, seed) not in terminal_ids:
            tasks.append((run_index, candidate, seed))
    return tuple(tasks)


def _record_child(
    path: Path,
    *,
    sweep_id: str,
    spec: SweepSpec,
    candidate: _Candidate,
    seed: int,
    device: int | None,
    completed: _ValidatedChild | None,
    pruning_reason: str | None,
    error: BaseException | None,
) -> None:
    document: dict[str, Any] = {
        "sweep_id": sweep_id,
        "child_id": _child_id(candidate.candidate_id, seed),
        "candidate_id": candidate.candidate_id,
        "seed": seed,
        "device": device,
        "overrides": candidate.overrides,
        "constraint_mode": spec.constraint_mode,
        "feasibility_tolerance": spec.feasibility_tolerance,
    }
    if completed is not None:
        document.update(
            {
                "status": "completed",
                "run_directory": completed.run_directory,
                "validation_objective": spec.validation_objective,
                "validation_value": completed.validation_value,
                "normalized_constraint_violation": (
                    completed.normalized_constraint_violation
                ),
                "feasible": completed.feasible,
                "compilation_signature": completed.compilation_signature,
                "run_identity": completed.run_identity,
                "dataset_fingerprint": completed.dataset_fingerprint,
                "config_fingerprint": completed.config_fingerprint,
                "candidate_config_fingerprint": (
                    completed.candidate_config_fingerprint
                ),
                "base_config_fingerprint": completed.base_config_fingerprint,
                "pruning_reason": None,
                "error": None,
            }
        )
    elif pruning_reason is not None:
        document.update(
            {
                "status": "pruned",
                "run_directory": None,
                "validation_objective": spec.validation_objective,
                "validation_value": None,
                "normalized_constraint_violation": None,
                "feasible": None,
                "compilation_signature": spec.compilation_signature,
                "run_identity": None,
                "dataset_fingerprint": None,
                "config_fingerprint": None,
                "candidate_config_fingerprint": None,
                "base_config_fingerprint": None,
                "pruning_reason": pruning_reason,
                "error": None,
            }
        )
    elif error is not None:
        document.update(
            {
                "status": "failed",
                "run_directory": None,
                "validation_objective": spec.validation_objective,
                "validation_value": None,
                "normalized_constraint_violation": None,
                "feasible": None,
                "compilation_signature": spec.compilation_signature,
                "run_identity": None,
                "dataset_fingerprint": None,
                "config_fingerprint": None,
                "candidate_config_fingerprint": None,
                "base_config_fingerprint": None,
                "pruning_reason": None,
                "error": f"{type(error).__name__}: {error}",
            }
        )
    else:
        raise RuntimeError("A child record requires one terminal outcome.")
    _append_jsonl(path, document)


def _run_tasks_sequentially(
    tasks: Sequence[tuple[int, _Candidate, int]],
    *,
    run_child: RunChild,
    base_config_path: str,
    sweep_id: str,
    spec: SweepSpec,
    child_path: Path,
) -> None:
    for _, candidate, seed in tasks:
        _finish_child(
            partial(
                run_child,
                base_config_path,
                candidate.overrides,
                seed,
                None,
            ),
            candidate=candidate,
            seed=seed,
            device=None,
            child_path=child_path,
            sweep_id=sweep_id,
            spec=spec,
        )


def _finish_child(
    wait_for_child_result: Callable[[], ChildRunResult],
    *,
    candidate: _Candidate,
    seed: int,
    device: int | None,
    child_path: Path,
    sweep_id: str,
    spec: SweepSpec,
) -> None:
    pruning_reason: str | None = None
    error: Exception | None = None
    try:
        completed = _validate_child_run_result(
            wait_for_child_result(), spec
        )
    except PrunedChildRun as pruned:
        completed = None
        pruning_reason = pruned.reason
    except Exception as failure:
        completed = None
        error = failure
    _record_child(
        child_path,
        sweep_id=sweep_id,
        spec=spec,
        candidate=candidate,
        seed=seed,
        device=device,
        completed=completed,
        pruning_reason=pruning_reason,
        error=error,
    )


def _run_tasks_on_gpus(
    tasks: Sequence[tuple[int, _Candidate, int]],
    *,
    run_child: RunChild,
    base_config_path: str,
    sweep_id: str,
    spec: SweepSpec,
    child_path: Path,
) -> None:
    context = multiprocessing.get_context("spawn")
    with ExitStack() as stack:
        executors = tuple(
            stack.enter_context(
                ProcessPoolExecutor(
                    max_workers=1,
                    mp_context=context,
                    initializer=_set_visible_gpu,
                    initargs=(device,),
                )
            )
            for device in spec.gpu_devices
        )
        submitted: dict[
            Future[ChildRunResult], list[tuple[_Candidate, int, int]]
        ] = {}
        runs_by_task_index: dict[int, Future[ChildRunResult]] = {}
        for task_index, candidate, seed in tasks:
            device = spec.gpu_devices[task_index % len(spec.gpu_devices)]
            # Random search can repeat a configuration. Its run directory is
            # shared, so never start concurrent writers for the same seed.
            if task_index not in runs_by_task_index:
                future = executors[task_index % len(executors)].submit(
                    run_child,
                    base_config_path,
                    candidate.overrides,
                    seed,
                    device,
                )
                runs_by_task_index[task_index] = future
                submitted[future] = []
            future = runs_by_task_index[task_index]
            submitted[future].append((candidate, seed, device))

        for future in as_completed(submitted):
            for candidate, seed, device in submitted[future]:
                _finish_child(
                    future.result,
                    candidate=candidate,
                    seed=seed,
                    device=device,
                    child_path=child_path,
                    sweep_id=sweep_id,
                    spec=spec,
                )


def _latest_child_records(
    records: Sequence[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for record in records:
        child_id = record.get("child_id")
        if type(child_id) is not str:
            raise ValueError("Every child-run record must contain child_id.")
        previous = latest.get(child_id)
        if previous is None or previous.get("status") not in {
            "completed",
            "pruned",
        }:
            latest[child_id] = record
    return latest


def _validate_stored_child_records(
    records: Sequence[dict[str, Any]],
    spec: SweepSpec,
    candidates: Sequence[_Candidate],
    sweep_id: str,
) -> None:
    """Bind every journal entry to its deterministic candidate task."""
    expected_headers: dict[str, dict[str, Any]] = {}
    for task_index, candidate, seed in _child_tasks(candidates, spec, set()):
        child_id = _child_id(candidate.candidate_id, seed)
        device = (
            None
            if spec.execution == "sequential"
            else spec.gpu_devices[task_index % len(spec.gpu_devices)]
        )
        expected_headers[child_id] = {
            "sweep_id": sweep_id,
            "child_id": child_id,
            "candidate_id": candidate.candidate_id,
            "seed": seed,
            "overrides": candidate.overrides,
            "device": device,
        }

    for record in records:
        child_id = record.get("child_id")
        if type(child_id) is not str:
            raise ValueError("Every stored child record must contain child_id.")
        expected = expected_headers.get(child_id)
        if expected is None:
            raise ValueError(
                f"Stored child_id {child_id!r} is not part of this sweep."
            )
        for name, expected_value in expected.items():
            actual_value = record.get(name)
            if (
                name not in record
                or canonical_json(actual_value) != canonical_json(expected_value)
            ):
                raise ValueError(
                    f"Stored child {child_id!r} changed its {name}."
                )
        if record.get("status") not in {"completed", "failed", "pruned"}:
            raise ValueError(f"Stored child {child_id!r} has an invalid status.")
        if record.get("validation_objective") != spec.validation_objective:
            raise ValueError(
                f"Stored child {child_id!r} changed validation objective."
            )
        if (
            record.get("constraint_mode") != spec.constraint_mode
            or record.get("feasibility_tolerance") != spec.feasibility_tolerance
        ):
            raise ValueError(
                f"Stored child {child_id!r} changed constraint selection protocol."
            )
        if record["status"] == "completed":
            run_directory = record.get("run_directory")
            value = record.get("validation_value")
            violation = record.get("normalized_constraint_violation")
            feasible = record.get("feasible")
            signature = record.get("compilation_signature")
            if not isinstance(run_directory, str) or not Path(
                run_directory
            ).is_dir():
                raise FileNotFoundError(
                    f"Stored completed child directory is unavailable: {child_id}"
                )
            _require_bound(value, "stored validation_value")
            violation = _require_bound(
                violation,
                "stored normalized_constraint_violation",
            )
            if violation < 0.0:
                raise ValueError(
                    "Stored normalized_constraint_violation must be non-negative."
                )
            if spec.constraint_mode == "soft":
                if feasible is not None:
                    raise ValueError("Stored soft child feasible must be null.")
            elif type(feasible) is not bool or feasible != (
                violation <= spec.feasibility_tolerance
            ):
                raise ValueError(
                    "Stored hard child feasible does not match the tolerance."
                )
            if not isinstance(signature, str) or not signature:
                raise ValueError(
                    f"Stored child {child_id!r} has no compilation signature."
                )
            for name in (
                "run_identity",
                "dataset_fingerprint",
                "config_fingerprint",
                "candidate_config_fingerprint",
                "base_config_fingerprint",
            ):
                digest = record.get(name)
                if (
                    not isinstance(digest, str)
                    or re.fullmatch(r"[0-9a-f]{64}", digest) is None
                ):
                    raise ValueError(
                        f"Stored child {child_id!r} has invalid {name}."
                    )
        elif record["status"] == "pruned":
            reason = record.get("pruning_reason")
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError(
                    f"Stored pruned child {child_id!r} has no pruning reason."
                )
        else:
            error = record.get("error")
            if not isinstance(error, str) or not error.strip():
                raise ValueError(
                    f"Stored failed child {child_id!r} has no error."
                )


def _locked_dataset_fingerprint(
    records: Mapping[str, dict[str, Any]],
    expected: str | None = None,
) -> str | None:
    """Require every completed child to use identical content and split IDs."""
    fingerprints = {
        record["dataset_fingerprint"]
        for record in records.values()
        if record.get("status") == "completed"
    }
    if len(fingerprints) > 1:
        raise ValueError(
            "Completed sweep children used different dataset content or splits."
        )
    actual = next(iter(fingerprints), None)
    if actual is not None and expected is not None and actual != expected:
        raise ValueError(
            "Completed sweep children used dataset content or splits that differ "
            "from the parent preflight lock."
        )
    return actual


def _locked_base_config_fingerprint(
    records: Mapping[str, dict[str, Any]],
    expected: str | None = None,
) -> str | None:
    """Require every child to retain the parent's non-swept scientific intent."""
    fingerprints = {
        record["base_config_fingerprint"]
        for record in records.values()
        if record.get("status") == "completed"
    }
    if len(fingerprints) > 1:
        raise ValueError(
            "Completed sweep children used different non-swept base configs."
        )
    actual = next(iter(fingerprints), None)
    if actual is not None and expected is not None and actual != expected:
        raise ValueError(
            "Completed sweep children changed the parent-locked non-swept "
            "scientific config."
        )
    return actual


def _parent_dataset_fingerprint(
    context_identity: Mapping[str, Any],
) -> str | None:
    """Read and verify the optional official-runner dataset preflight lock."""
    parent_lock = context_identity.get("parent_lock")
    if parent_lock is None:
        return None
    if not isinstance(parent_lock, Mapping):
        raise TypeError("context_identity.parent_lock must be a mapping.")
    dataset = parent_lock.get("dataset")
    declared = parent_lock.get("dataset_fingerprint")
    if not isinstance(dataset, Mapping):
        raise TypeError("parent_lock.dataset must be a mapping.")
    computed = fingerprint_json(dataset)
    if declared != computed:
        raise ValueError("parent_lock.dataset_fingerprint does not match dataset.")
    return computed


def _parent_base_config_fingerprint(
    context_identity: Mapping[str, Any],
) -> str | None:
    parent_lock = context_identity.get("parent_lock")
    if parent_lock is None:
        return None
    if not isinstance(parent_lock, Mapping):
        raise TypeError("context_identity.parent_lock must be a mapping.")
    config = parent_lock.get("base_resolved_config")
    fingerprint = parent_lock.get("base_resolved_config_fingerprint")
    if not isinstance(config, Mapping):
        raise TypeError("parent_lock.base_resolved_config must be a mapping.")
    computed = fingerprint_json(config)
    if fingerprint != computed:
        raise ValueError(
            "parent_lock base config fingerprint does not match its document."
        )
    return computed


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
            child_records.get(_child_id(candidate.candidate_id, seed))
            for seed in spec.train_seeds
        )
        successes = tuple(
            record for record in records
            if record is not None and record.get("status") == "completed"
        )
        values = tuple(float(record["validation_value"]) for record in successes)
        violations = tuple(
            float(record["normalized_constraint_violation"])
            for record in successes
        )
        signatures = sorted(
            {record["compilation_signature"] for record in successes}
        )
        if len(signatures) > 1:
            raise ValueError(
                f"Candidate {candidate.candidate_id} reported inconsistent "
                "compilation signatures across seeds."
            )
        candidate_config_fingerprints = {
            record["candidate_config_fingerprint"] for record in successes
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
            {record["config_fingerprint"] for record in successes}
        )
        eligible = len(successes) >= spec.min_successful_seeds
        summaries.append(
            {
                "sweep_id": sweep_id,
                "candidate_id": candidate.candidate_id,
                "candidate_index": candidate.index,
                "overrides": candidate.overrides,
                "status": "eligible" if eligible else "insufficient_successes",
                "successful_seeds": [record["seed"] for record in successes],
                "failed_seeds": [
                    seed
                    for seed, record in zip(spec.train_seeds, records, strict=True)
                    if record is None or record.get("status") == "failed"
                ],
                "pruned_seeds": [
                    seed
                    for seed, record in zip(spec.train_seeds, records, strict=True)
                    if record is not None and record.get("status") == "pruned"
                ],
                "validation_objective": spec.validation_objective,
                "seed_aggregation": spec.seed_aggregation,
                "aggregate_validation_value": (
                    float(aggregate(values)) if eligible else None
                ),
                "aggregate_normalized_constraint_violation": (
                    (
                        float(max(violations))
                        if spec.constraint_mode == "hard"
                        else float(aggregate(violations))
                    )
                    if eligible
                    else None
                ),
                "feasible": (
                    all(record["feasible"] for record in successes)
                    if eligible and spec.constraint_mode == "hard"
                    else None
                ),
                "compilation_signatures": signatures,
                "config_fingerprints": config_fingerprints,
                "candidate_config_fingerprint": candidate_config_fingerprint,
                "base_config_fingerprint": (
                    successes[0]["base_config_fingerprint"]
                    if successes
                    else None
                ),
                "selected": False,
            }
        )
    return tuple(summaries)


def _select_summary(
    summaries: Sequence[dict[str, Any]],
    spec: SweepSpec,
) -> dict[str, Any]:
    eligible = tuple(
        summary for summary in summaries if summary["status"] == "eligible"
    )
    if not eligible:
        raise RuntimeError("No candidate reached min_successful_seeds.")
    if spec.constraint_mode == "soft":
        key = lambda summary: (
            -summary["aggregate_validation_value"], summary["candidate_id"]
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
    return min(eligible, key=key)


def _selection_from_document(document: Mapping[str, Any]) -> SweepSelection:
    return SweepSelection(
        sweep_id=document["sweep_id"],
        candidate_id=document["candidate_id"],
        overrides=document["overrides"],
        constraint_mode=document["constraint_mode"],
        aggregate_validation_value=float(
            document["aggregate_validation_value"]
        ),
        aggregate_normalized_constraint_violation=float(
            document["aggregate_normalized_constraint_violation"]
        ),
        feasible=document["feasible"],
        final_run_directory=document.get("final_run_directory"),
    )


def _complete_final_run(
    selection_path: Path,
    selection: dict[str, Any],
    *,
    run_final: RunFinal | None,
    base_config_path: str,
) -> dict[str, Any]:
    status = selection.get("final_status")
    if status == "completed":
        return selection
    if run_final is None:
        if status in {"pending", "failed"}:
            raise RuntimeError(
                "The locked sweep has an unfinished final run; provide run_final "
                "to resume it."
            )
        return selection
    selection["final_status"] = "pending"
    selection["final_error"] = None
    write_json_document(selection_path, selection)
    try:
        final_result = run_final(
            base_config_path,
            selection["overrides"],
            selection["candidate_id"],
        )
        if type(final_result) is not FinalRunResult:
            raise TypeError("run_final must return FinalRunResult.")
        run_directory = Path(final_result.run_directory)
        if not run_directory.is_dir():
            raise FileNotFoundError(
                f"Final run directory does not exist: {run_directory}"
            )
    except Exception as error:
        selection["final_status"] = "failed"
        selection["final_error"] = f"{type(error).__name__}: {error}"
        write_json_document(selection_path, selection)
        raise
    selection["final_status"] = "completed"
    selection["final_run_directory"] = str(run_directory.resolve())
    write_json_document(selection_path, selection)
    return selection


def run_sweep(
    output_directory: str | Path,
    spec: SweepSpec,
    *,
    run_child: RunChild,
    run_final: RunFinal | None = None,
    context_identity: Mapping[str, Any] | None = None,
    validate_completed_child: ValidateCompletedChild | None = None,
) -> SweepSelection:
    """Run one controller at a time for a deterministic local sweep."""
    output = Path(output_directory)
    with _sweep_lock(output):
        return _run_sweep_unlocked(
            output,
            spec,
            run_child=run_child,
            run_final=run_final,
            context_identity=context_identity,
            validate_completed_child=validate_completed_child,
        )


def _run_sweep_unlocked(
    output_directory: str | Path,
    spec: SweepSpec,
    *,
    run_child: RunChild,
    run_final: RunFinal | None = None,
    context_identity: Mapping[str, Any] | None = None,
    validate_completed_child: ValidateCompletedChild | None = None,
) -> SweepSelection:
    """Run or resume one deterministic validation-selected local sweep."""
    if type(spec) is not SweepSpec:
        raise TypeError("spec must be SweepSpec.")
    if not callable(run_child):
        raise TypeError("run_child must be callable.")
    if run_final is not None and not callable(run_final):
        raise TypeError("run_final must be callable.")
    if validate_completed_child is not None and not callable(
        validate_completed_child
    ):
        raise TypeError("validate_completed_child must be callable.")

    base_config = Path(spec.base_config_path).resolve()
    if not base_config.is_file():
        raise FileNotFoundError(f"Base config does not exist: {base_config}")
    base_config_sha256 = hashlib.sha256(base_config.read_bytes()).hexdigest()
    context_document = dict(context_identity or {})
    canonical_json(context_document)
    expected_dataset_fingerprint = _parent_dataset_fingerprint(
        context_document
    )
    expected_base_config_fingerprint = _parent_base_config_fingerprint(
        context_document
    )
    identity = {
        "format_version": SWEEP_FORMAT_VERSION,
        "base_config_sha256": base_config_sha256,
        "spec": spec.to_document(),
        "context_identity": context_document,
    }
    sweep_id = fingerprint_json(identity)
    candidates, sampler = _generate_candidates(spec, sweep_id)
    sweep_document = {
        **identity,
        "sweep_id": sweep_id,
        "sampler": sampler,
    }

    output = Path(output_directory)
    sweep_path = output / "sweep.json"
    candidate_path = output / "candidates.jsonl"
    child_path = output / "child_runs.jsonl"
    selection_path = output / "selection.json"
    if output.exists() and not sweep_path.is_file():
        raise ValueError(f"Existing sweep directory lacks sweep.json: {output}")
    resuming = sweep_path.is_file()
    if resuming:
        if _read_json(sweep_path) != sweep_document:
            raise ValueError("Sweep identity changed; resume requires the exact spec.")
    else:
        _initialize_sweep(output, sweep_document)
    if resuming and (not candidate_path.is_file() or not child_path.is_file()):
        raise ValueError("Existing sweep is missing its JSONL records.")
    candidate_path.touch(exist_ok=True)
    child_path.touch(exist_ok=True)

    if selection_path.is_file():
        stored_child_records = _read_jsonl(child_path)
        _validate_stored_child_records(
            stored_child_records,
            spec,
            candidates,
            sweep_id,
        )
        child_records = _latest_child_records(stored_child_records)
        _validate_completed_children(child_records, validate_completed_child)
        dataset_fingerprint = _locked_dataset_fingerprint(
            child_records,
            expected_dataset_fingerprint,
        )
        base_config_fingerprint = _locked_base_config_fingerprint(
            child_records,
            expected_base_config_fingerprint,
        )
        summaries = list(
            _candidate_summaries(candidates, spec, child_records, sweep_id)
        )
        expected = _select_summary(summaries, spec)
        for summary in summaries:
            summary["selected"] = (
                summary["candidate_id"] == expected["candidate_id"]
            )
        if _read_jsonl(candidate_path) != tuple(summaries):
            raise ValueError(
                "candidates.jsonl does not match completed child records."
            )
        selection = _read_json(selection_path)
        selected_candidate = next(
            (
                candidate
                for candidate in candidates
                if candidate.candidate_id == selection.get("candidate_id")
            ),
            None,
        )
        if (
            selection.get("sweep_id") != sweep_id
            or selection.get("locked") is not True
            or selected_candidate is None
            or selection.get("overrides") != selected_candidate.overrides
            or selection.get("candidate_id") != expected["candidate_id"]
            or selection.get("aggregate_validation_value")
            != expected["aggregate_validation_value"]
            or selection.get("aggregate_normalized_constraint_violation")
            != expected["aggregate_normalized_constraint_violation"]
            or selection.get("feasible") != expected["feasible"]
            or selection.get("successful_seeds")
            != expected["successful_seeds"]
            or selection.get("compilation_signatures")
            != expected["compilation_signatures"]
            or selection.get("config_fingerprints")
            != expected["config_fingerprints"]
            or selection.get("candidate_config_fingerprint")
            != expected["candidate_config_fingerprint"]
            or selection.get("base_config_fingerprint")
            != base_config_fingerprint
            or selection.get("dataset_fingerprint") != dataset_fingerprint
        ):
            raise ValueError("selection.json does not match the locked sweep identity.")
        selection = _complete_final_run(
            selection_path,
            selection,
            run_final=run_final,
            base_config_path=str(base_config),
        )
        return _selection_from_document(selection)

    child_records = _read_jsonl(child_path)
    _validate_stored_child_records(
        child_records,
        spec,
        candidates,
        sweep_id,
    )
    latest_children = _latest_child_records(child_records)
    _validate_completed_children(latest_children, validate_completed_child)
    _locked_dataset_fingerprint(
        latest_children,
        expected_dataset_fingerprint,
    )
    _locked_base_config_fingerprint(
        latest_children,
        expected_base_config_fingerprint,
    )
    terminal_ids = {
        child_id
        for child_id, record in latest_children.items()
        if record.get("status") in {"completed", "pruned"}
    }
    tasks = _child_tasks(candidates, spec, terminal_ids)
    if spec.execution == "sequential":
        _run_tasks_sequentially(
            tasks,
            run_child=run_child,
            base_config_path=str(base_config),
            sweep_id=sweep_id,
            spec=spec,
            child_path=child_path,
        )
    else:
        _run_tasks_on_gpus(
            tasks,
            run_child=run_child,
            base_config_path=str(base_config),
            sweep_id=sweep_id,
            spec=spec,
            child_path=child_path,
        )

    stored_child_records = _read_jsonl(child_path)
    _validate_stored_child_records(
        stored_child_records,
        spec,
        candidates,
        sweep_id,
    )
    latest_children = _latest_child_records(stored_child_records)
    _validate_completed_children(latest_children, validate_completed_child)
    dataset_fingerprint = _locked_dataset_fingerprint(
        latest_children,
        expected_dataset_fingerprint,
    )
    base_config_fingerprint = _locked_base_config_fingerprint(
        latest_children,
        expected_base_config_fingerprint,
    )
    summaries = list(
        _candidate_summaries(candidates, spec, latest_children, sweep_id)
    )
    _write_jsonl(candidate_path, summaries)
    selected = _select_summary(summaries, spec)
    for summary in summaries:
        summary["selected"] = summary["candidate_id"] == selected["candidate_id"]
    _write_jsonl(candidate_path, summaries)

    selection = {
        "format_version": SWEEP_FORMAT_VERSION,
        "sweep_id": sweep_id,
        "locked": True,
        "candidate_id": selected["candidate_id"],
        "overrides": selected["overrides"],
        "constraint_mode": spec.constraint_mode,
        "feasibility_tolerance": spec.feasibility_tolerance,
        "validation_objective": spec.validation_objective,
        "seed_aggregation": spec.seed_aggregation,
        "direction": spec.direction,
        "aggregate_validation_value": selected["aggregate_validation_value"],
        "aggregate_normalized_constraint_violation": selected[
            "aggregate_normalized_constraint_violation"
        ],
        "feasible": selected["feasible"],
        "successful_seeds": selected["successful_seeds"],
        "tie_break": spec.tie_break,
        "compilation_signatures": selected["compilation_signatures"],
        "config_fingerprints": selected["config_fingerprints"],
        "candidate_config_fingerprint": selected[
            "candidate_config_fingerprint"
        ],
        "base_config_fingerprint": base_config_fingerprint,
        "dataset_fingerprint": dataset_fingerprint,
        "final_status": "not_requested",
        "final_run_directory": None,
        "final_error": None,
    }
    write_json_document(selection_path, selection)
    selection = _complete_final_run(
        selection_path,
        selection,
        run_final=run_final,
        base_config_path=str(base_config),
    )
    return _selection_from_document(selection)


def _validate_completed_children(
    records: Mapping[str, dict[str, Any]],
    validator: ValidateCompletedChild | None,
) -> None:
    """Apply an optional artifact-aware validator outside the generic journal."""
    if validator is None:
        return
    for child_id in sorted(records):
        record = records[child_id]
        if record.get("status") == "completed":
            validator(record)


def _initialize_sweep(output: Path, document: Mapping[str, Any]) -> None:
    """Publish the parent header and empty journals as one directory rename."""
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(
            prefix=f".{output.name}.", suffix=".tmp", dir=output.parent
        )
    )
    try:
        write_json_document(staging / "sweep.json", document)
        (staging / "candidates.jsonl").touch()
        (staging / "child_runs.jsonl").touch()
        _fsync_directory(staging)
        os.replace(staging, output)
        _fsync_directory(output.parent)
    finally:
        if staging.exists():
            for child in staging.iterdir():
                child.unlink()
            staging.rmdir()


@contextmanager
def _sweep_lock(output: Path):
    """Reject concurrent controllers while allowing crash-safe OS lock release."""
    output.parent.mkdir(parents=True, exist_ok=True)
    lock_path = output.parent / f".{output.name}.lock"
    stream = lock_path.open("a+b")
    stream.seek(0, os.SEEK_END)
    if stream.tell() == 0:
        stream.write(b"0")
        stream.flush()
    try:
        if os.name == "nt":
            import msvcrt

            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise RuntimeError(
                    f"Another sweep controller owns {output}."
                ) from error
        else:
            import fcntl

            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError(
                    f"Another sweep controller owns {output}."
                ) from error
        yield
    finally:
        if os.name == "nt":
            import msvcrt

            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        stream.close()
