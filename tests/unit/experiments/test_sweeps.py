from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path

import pytest

from sageflex.experiments.sweeps import (
    Choice,
    ChildRunResult,
    FinalRunResult,
    Grid,
    IntUniform,
    LogUniform,
    PrunedChildRun,
    SweepSpec,
    Uniform,
    _sweep_lock,
    run_sweep,
)


RUN_IDENTITY = "a" * 64
DATASET_FINGERPRINT = "b" * 64
CONFIG_FINGERPRINT = "c" * 64
CANDIDATE_CONFIG_FINGERPRINT = "d" * 64
BASE_CONFIG_FINGERPRINT = "e" * 64


def _write_config(root: Path) -> Path:
    path = root / "config.py"
    path.write_text("config = {'algorithm': 'ippo'}\n", encoding="utf-8")
    return path


def _records(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def _write_records(path: Path, records: list[dict]) -> None:
    path.write_text(
        "".join(f"{json.dumps(record, sort_keys=True)}\n" for record in records),
        encoding="utf-8",
    )


def _grid_spec(config: Path, **changes) -> SweepSpec:
    values = {
        "base_config_path": str(config),
        "parameters": {
            "algorithm.hidden_dim": Grid((8, 16)),
            "algorithm.learning_rate": Grid((0.001, 0.01)),
        },
        "train_seeds": (3, 7),
        "constraint_mode": "hard",
        "feasibility_tolerance": 1.0,
        "seed_aggregation": "mean",
        "min_successful_seeds": 2,
        "candidate_count": 4,
        "sampler_seed": 19,
        "execution": "sequential",
        "compilation_signature": "hems-a2-t8",
    }
    values.update(changes)
    return SweepSpec(**values)


def _successful_child(root: Path, values: list[tuple[dict, int]]):
    def run_child(config_path, overrides, seed, device):
        del config_path
        assert device is None
        values.append((dict(overrides), seed))
        run_directory = root / f"run-{len(values):03d}"
        run_directory.mkdir(parents=True)
        return ChildRunResult(
            str(run_directory),
            1.0,
            0.0,
            True,
            RUN_IDENTITY,
            DATASET_FINGERPRINT,
            CONFIG_FINGERPRINT,
            CANDIDATE_CONFIG_FINGERPRINT,
            BASE_CONFIG_FINGERPRINT,
        )

    return run_child


def test_sweep_rejects_aliased_training_seeds_but_keeps_numpy_sampler_seed(tmp_path):
    config = _write_config(tmp_path)
    spec = _grid_spec(config, train_seeds=(0, 2**32 - 1), sampler_seed=2**64)
    assert spec.sampler_seed == 2**64
    with pytest.raises(ValueError, match="train_seeds.*uint32"):
        _grid_spec(config, train_seeds=(0, 2**32))


def _gpu_child(config_path, overrides, seed, device):
    del overrides
    assert device is not None
    visible_device = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible_device != str(device):
        raise AssertionError(
            f"worker saw CUDA_VISIBLE_DEVICES={visible_device!r}, device={device}"
        )
    run_directory = Path(config_path).parent / f"gpu-run-{seed}-{device}"
    run_directory.mkdir()
    return ChildRunResult(
        str(run_directory),
        float(seed),
        0.0,
        True,
        RUN_IDENTITY,
        DATASET_FINGERPRINT,
        CONFIG_FINGERPRINT,
        CANDIDATE_CONFIG_FINGERPRINT,
        BASE_CONFIG_FINGERPRINT,
        compilation_signature="hems-a1-t8",
    )


def test_grid_is_deterministic_and_equal_values_tie_break_by_candidate_id(
    tmp_path: Path,
) -> None:
    config = _write_config(tmp_path)
    spec = _grid_spec(config)
    calls_a: list[tuple[dict, int]] = []
    calls_b: list[tuple[dict, int]] = []

    first = run_sweep(
        tmp_path / "sweep-a",
        spec,
        run_child=_successful_child(tmp_path / "children-a", calls_a),
    )
    second = run_sweep(
        tmp_path / "sweep-b",
        spec,
        run_child=_successful_child(tmp_path / "children-b", calls_b),
    )

    candidates_a = _records(tmp_path / "sweep-a" / "candidates.jsonl")
    candidates_b = _records(tmp_path / "sweep-b" / "candidates.jsonl")
    ids = [record["candidate_id"] for record in candidates_a]
    assert calls_a == calls_b
    assert candidates_a == candidates_b
    assert len(candidates_a) == 4
    assert first.sweep_id == second.sweep_id
    assert first.candidate_id == second.candidate_id == min(ids)
    assert sum(record["selected"] for record in candidates_a) == 1
    assert json.loads(
        (tmp_path / "sweep-a" / "sweep.json").read_text()
    )["sampler"]["next_candidate_index"] == 4
    assert spec.final_fit_data == "train_only"
    assert spec.failed_seed_treatment == "exclude"
    assert spec.pruned_seed_treatment == "exclude"
    assert spec.tie_break == "candidate_id"
    assert json.loads(
        (tmp_path / "sweep-a" / "sweep.json").read_text()
    )["spec"] == spec.to_document()


def test_random_candidates_and_sampler_state_are_reproducible(
    tmp_path: Path,
) -> None:
    config = _write_config(tmp_path)
    spec = SweepSpec(
        base_config_path=str(config),
        parameters={
            "algorithm.activation": Choice(("tanh", "relu")),
            "algorithm.entropy": Uniform(0.0, 0.1),
            "algorithm.hidden_dim": IntUniform(8, 32),
            "algorithm.learning_rate": LogUniform(1e-5, 1e-3),
        },
        train_seeds=(1,),
        constraint_mode="hard",
        feasibility_tolerance=1.0,
        seed_aggregation="mean",
        min_successful_seeds=1,
        candidate_count=5,
        sampler_seed=123,
        execution="sequential",
        compilation_signature="random-signature",
    )
    first_calls: list[tuple[dict, int]] = []
    second_calls: list[tuple[dict, int]] = []

    run_sweep(
        tmp_path / "random-a",
        spec,
        run_child=_successful_child(tmp_path / "random-children-a", first_calls),
    )
    run_sweep(
        tmp_path / "random-b",
        spec,
        run_child=_successful_child(tmp_path / "random-children-b", second_calls),
    )

    assert first_calls == second_calls
    sweep_a = json.loads((tmp_path / "random-a" / "sweep.json").read_text())
    sweep_b = json.loads((tmp_path / "random-b" / "sweep.json").read_text())
    assert sweep_a["sampler"] == sweep_b["sampler"]
    assert sweep_a["sampler"]["initial_state"] != sweep_a["sampler"]["final_state"]
    assert [
        record["candidate_id"]
        for record in _records(tmp_path / "random-a" / "candidates.jsonl")
    ] == [
        record["candidate_id"]
        for record in _records(tmp_path / "random-b" / "candidates.jsonl")
    ]


def test_sweep_spec_rejects_unknown_final_fit_data_policy(tmp_path: Path) -> None:
    config = _write_config(tmp_path)
    with pytest.raises(ValueError, match="final_fit_data"):
        _grid_spec(config, final_fit_data="merge_everything")


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("failed_seed_treatment", "retry_forever"),
        ("pruned_seed_treatment", "count_as_failure"),
        ("tie_break", "first_finished"),
    ),
)
def test_sweep_spec_rejects_undeclared_outcome_rules(
    tmp_path: Path,
    field: str,
    value: str,
) -> None:
    config = _write_config(tmp_path)
    with pytest.raises(ValueError, match=field):
        _grid_spec(config, **{field: value})


def test_pruned_children_are_recorded_and_excluded_from_aggregation(
    tmp_path: Path,
) -> None:
    config = _write_config(tmp_path)
    spec = _grid_spec(
        config,
        parameters={"algorithm.hidden_dim": Grid((8, 16))},
        train_seeds=(0, 1),
        min_successful_seeds=2,
        candidate_count=2,
    )

    def child(config_path, overrides, seed, device):
        del config_path, device
        hidden_dim = overrides["algorithm.hidden_dim"]
        if hidden_dim == 8 and seed == 1:
            raise PrunedChildRun("validation plateau")
        run_directory = tmp_path / f"pruned-{hidden_dim}-{seed}"
        run_directory.mkdir()
        return ChildRunResult(
            str(run_directory),
            float(hidden_dim + seed),
            0.0,
            True,
            RUN_IDENTITY,
            DATASET_FINGERPRINT,
            CONFIG_FINGERPRINT,
            CANDIDATE_CONFIG_FINGERPRINT,
            BASE_CONFIG_FINGERPRINT,
        )

    selection = run_sweep(tmp_path / "pruning", spec, run_child=child)
    children = _records(tmp_path / "pruning" / "child_runs.jsonl")
    candidates = _records(tmp_path / "pruning" / "candidates.jsonl")
    pruned = next(record for record in children if record["status"] == "pruned")
    rejected = next(
        record
        for record in candidates
        if record["overrides"]["algorithm.hidden_dim"] == 8
    )

    assert pruned["pruning_reason"] == "validation plateau"
    assert pruned["validation_value"] is None
    assert pruned["error"] is None
    assert rejected["status"] == "insufficient_successes"
    assert rejected["successful_seeds"] == [0]
    assert rejected["failed_seeds"] == []
    assert rejected["pruned_seeds"] == [1]
    assert selection.candidate_id != rejected["candidate_id"]


def test_pruned_child_requires_a_reason() -> None:
    with pytest.raises(ValueError, match="non-empty reason"):
        PrunedChildRun("   ")


def test_completed_child_validator_runs_before_selection_and_resume(
    tmp_path: Path,
) -> None:
    config = _write_config(tmp_path)
    spec = _grid_spec(
        config,
        parameters={"algorithm.hidden_dim": Grid((8,))},
        train_seeds=(3,),
        min_successful_seeds=1,
        candidate_count=1,
    )
    validations = []

    run_sweep(
        tmp_path / "validated",
        spec,
        run_child=_successful_child(tmp_path / "children", []),
        validate_completed_child=lambda record: validations.append(
            record["child_id"]
        ),
    )
    assert len(validations) == 1

    validations.clear()
    run_sweep(
        tmp_path / "validated",
        spec,
        run_child=_successful_child(tmp_path / "unused", []),
        validate_completed_child=lambda record: validations.append(
            record["child_id"]
        ),
    )
    assert len(validations) == 1


@pytest.mark.parametrize(
    ("field", "replacement"),
    (
        ("sweep_id", "f" * 64),
        ("child_id", "forged-child"),
        ("candidate_id", "forged-candidate"),
        ("seed", 99),
        ("overrides", {"algorithm.hidden_dim": 99}),
        ("device", 0),
    ),
)
def test_resume_rejects_tampered_child_journal_identity(
    tmp_path: Path,
    field: str,
    replacement: object,
) -> None:
    config = _write_config(tmp_path)
    spec = _grid_spec(
        config,
        parameters={"algorithm.hidden_dim": Grid((8,))},
        train_seeds=(3,),
        min_successful_seeds=1,
        candidate_count=1,
    )
    sweep = tmp_path / "tampered-journal"
    run_sweep(
        sweep,
        spec,
        run_child=_successful_child(tmp_path / "children", []),
    )
    child_path = sweep / "child_runs.jsonl"
    records = _records(child_path)
    records[0][field] = replacement
    _write_records(child_path, records)
    resumed_calls: list[tuple[dict, int]] = []

    with pytest.raises(ValueError, match=field):
        run_sweep(
            sweep,
            spec,
            run_child=_successful_child(tmp_path / "unused", resumed_calls),
        )

    assert resumed_calls == []


def test_resume_rejects_swapped_candidate_headers_in_child_journal(
    tmp_path: Path,
) -> None:
    config = _write_config(tmp_path)
    spec = _grid_spec(
        config,
        parameters={"algorithm.hidden_dim": Grid((8, 16))},
        train_seeds=(3,),
        min_successful_seeds=1,
        candidate_count=2,
    )
    sweep = tmp_path / "swapped-journal"
    run_sweep(
        sweep,
        spec,
        run_child=_successful_child(tmp_path / "children", []),
    )
    child_path = sweep / "child_runs.jsonl"
    records = _records(child_path)
    records[0]["candidate_id"], records[1]["candidate_id"] = (
        records[1]["candidate_id"],
        records[0]["candidate_id"],
    )
    records[0]["overrides"], records[1]["overrides"] = (
        records[1]["overrides"],
        records[0]["overrides"],
    )
    _write_records(child_path, records)
    resumed_calls: list[tuple[dict, int]] = []

    with pytest.raises(ValueError, match="candidate_id"):
        run_sweep(
            sweep,
            spec,
            run_child=_successful_child(tmp_path / "unused", resumed_calls),
        )

    assert resumed_calls == []


def test_resume_validates_even_a_duplicate_after_a_completed_child(
    tmp_path: Path,
) -> None:
    config = _write_config(tmp_path)
    spec = _grid_spec(
        config,
        parameters={"algorithm.hidden_dim": Grid((8,))},
        train_seeds=(3,),
        min_successful_seeds=1,
        candidate_count=1,
    )
    sweep = tmp_path / "duplicate-journal"
    run_sweep(
        sweep,
        spec,
        run_child=_successful_child(tmp_path / "children", []),
    )
    child_path = sweep / "child_runs.jsonl"
    records = _records(child_path)
    records.append({**records[0], "candidate_id": "forged-candidate"})
    _write_records(child_path, records)

    with pytest.raises(ValueError, match="candidate_id"):
        run_sweep(
            sweep,
            spec,
            run_child=_successful_child(tmp_path / "unused", []),
        )


def test_resume_skips_completed_children_and_rejects_identity_changes(
    tmp_path: Path,
) -> None:
    config = _write_config(tmp_path)
    spec = _grid_spec(
        config,
        parameters={"algorithm.hidden_dim": Grid((8, 16))},
        train_seeds=(1, 2),
        candidate_count=2,
    )
    first_calls: list[tuple[dict, int]] = []

    def interrupted(config_path, overrides, seed, device):
        del config_path, device
        if len(first_calls) == 2:
            raise KeyboardInterrupt
        first_calls.append((dict(overrides), seed))
        run_directory = tmp_path / f"initial-{len(first_calls)}"
        run_directory.mkdir()
        return ChildRunResult(
            str(run_directory),
            float(seed),
            0.0,
            True,
            RUN_IDENTITY,
            DATASET_FINGERPRINT,
            CONFIG_FINGERPRINT,
            CANDIDATE_CONFIG_FINGERPRINT,
            BASE_CONFIG_FINGERPRINT,
        )

    with pytest.raises(KeyboardInterrupt):
        run_sweep(tmp_path / "resume", spec, run_child=interrupted)
    assert len(_records(tmp_path / "resume" / "child_runs.jsonl")) == 2

    resumed_calls: list[tuple[dict, int]] = []
    run_sweep(
        tmp_path / "resume",
        spec,
        run_child=_successful_child(tmp_path / "resumed", resumed_calls),
    )
    records = _records(tmp_path / "resume" / "child_runs.jsonl")
    assert len(resumed_calls) == 2
    assert len(records) == 4
    assert len({record["child_id"] for record in records}) == 4

    after_selection_calls: list[tuple[dict, int]] = []
    run_sweep(
        tmp_path / "resume",
        spec,
        run_child=_successful_child(
            tmp_path / "after-selection", after_selection_calls
        ),
    )
    assert after_selection_calls == []
    assert len(_records(tmp_path / "resume" / "child_runs.jsonl")) == 4

    changed = replace(spec, sampler_seed=20)
    with pytest.raises(ValueError, match="identity changed"):
        run_sweep(
            tmp_path / "resume",
            changed,
            run_child=_successful_child(tmp_path / "unused", []),
        )

    config.write_text("config = {'algorithm': 'prdl-mappo'}\n")
    with pytest.raises(ValueError, match="identity changed"):
        run_sweep(
            tmp_path / "resume",
            spec,
            run_child=_successful_child(tmp_path / "unused-config", []),
        )


def test_sweep_rejects_dataset_or_resolved_config_drift_across_seeds(
    tmp_path: Path,
) -> None:
    config = _write_config(tmp_path)
    spec = _grid_spec(
        config,
        parameters={"algorithm.hidden_dim": Grid((8,))},
        train_seeds=(1, 2),
        candidate_count=1,
    )

    def child_with_drift(_config_path, _overrides, seed, _device):
        run_directory = tmp_path / f"drift-{seed}"
        run_directory.mkdir()
        return ChildRunResult(
            str(run_directory),
            float(seed),
            0.0,
            True,
            RUN_IDENTITY,
            DATASET_FINGERPRINT if seed == 1 else "d" * 64,
            CONFIG_FINGERPRINT,
            CANDIDATE_CONFIG_FINGERPRINT,
            BASE_CONFIG_FINGERPRINT,
        )

    with pytest.raises(ValueError, match="different dataset content or splits"):
        run_sweep(tmp_path / "dataset-drift", spec, run_child=child_with_drift)

    def child_with_config_drift(_config_path, _overrides, seed, _device):
        run_directory = tmp_path / f"config-drift-{seed}"
        run_directory.mkdir()
        return ChildRunResult(
            str(run_directory),
            float(seed),
            0.0,
            True,
            RUN_IDENTITY,
            DATASET_FINGERPRINT,
            CONFIG_FINGERPRINT if seed == 1 else "f" * 64,
            CANDIDATE_CONFIG_FINGERPRINT if seed == 1 else "a" * 64,
            BASE_CONFIG_FINGERPRINT,
        )

    with pytest.raises(ValueError, match="inconsistent resolved configs"):
        run_sweep(
            tmp_path / "config-drift",
            spec,
            run_child=child_with_config_drift,
        )


def test_candidate_selection_accepts_distinct_hardware_compilation_signatures(tmp_path):
    spec = _grid_spec(
        _write_config(tmp_path),
        parameters={"algorithm.hidden_dim": Grid((8,))},
        candidate_count=1,
        compilation_signature=None,
    )
    child = _successful_child(tmp_path, [])

    def run_on_distinct_hardware(config_path, overrides, seed, device):
        return replace(
            child(config_path, overrides, seed, device),
            compilation_signature=f"hardware-{seed}",
        )

    output = tmp_path / "sweep"
    selection = run_sweep(output, spec, run_child=run_on_distinct_hardware)
    assert selection.aggregate_validation_value == 1.0
    selected = json.loads((output / "selection.json").read_text())
    assert selected["compilation_signatures"] == ["hardware-3", "hardware-7"]


def test_failures_and_minimum_seed_count_control_median_selection(
    tmp_path: Path,
) -> None:
    config = _write_config(tmp_path)
    spec = _grid_spec(
        config,
        parameters={"algorithm.hidden_dim": Grid((8, 16))},
        train_seeds=(0, 1, 2),
        seed_aggregation="median",
        min_successful_seeds=2,
        candidate_count=2,
    )

    def child(config_path, overrides, seed, device):
        del config_path, device
        hidden_dim = overrides["algorithm.hidden_dim"]
        if hidden_dim == 8 and seed != 0:
            raise RuntimeError("deliberate child failure")
        run_directory = tmp_path / f"child-{hidden_dim}-{seed}"
        run_directory.mkdir()
        return ChildRunResult(
            str(run_directory),
            float(hidden_dim + seed),
            0.0,
            True,
            RUN_IDENTITY,
            DATASET_FINGERPRINT,
            CONFIG_FINGERPRINT,
            CANDIDATE_CONFIG_FINGERPRINT,
            BASE_CONFIG_FINGERPRINT,
        )

    selection = run_sweep(tmp_path / "failure", spec, run_child=child)
    candidates = _records(tmp_path / "failure" / "candidates.jsonl")
    children = _records(tmp_path / "failure" / "child_runs.jsonl")
    rejected = next(
        record
        for record in candidates
        if record["overrides"]["algorithm.hidden_dim"] == 8
    )
    selected = next(record for record in candidates if record["selected"])

    assert rejected["status"] == "insufficient_successes"
    assert rejected["failed_seeds"] == [1, 2]
    assert sum(record["status"] == "failed" for record in children) == 2
    assert selected["overrides"]["algorithm.hidden_dim"] == 16
    assert selected["aggregate_validation_value"] == 17.0
    assert selection.candidate_id == selected["candidate_id"]


def test_test_callback_runs_only_after_validation_selection_is_locked(
    tmp_path: Path,
) -> None:
    config = _write_config(tmp_path)
    spec = _grid_spec(
        config,
        parameters={"algorithm.hidden_dim": Grid((8, 16))},
        train_seeds=(5,),
        min_successful_seeds=1,
        candidate_count=2,
    )
    events: list[str] = []
    sweep_dir = tmp_path / "final"

    def child(config_path, overrides, seed, device):
        del config_path, seed, device
        events.append("validation")
        hidden_dim = overrides["algorithm.hidden_dim"]
        run_directory = tmp_path / f"validation-{hidden_dim}"
        run_directory.mkdir()
        return ChildRunResult(
            str(run_directory),
            float(hidden_dim),
            0.0,
            True,
            RUN_IDENTITY,
            DATASET_FINGERPRINT,
            CONFIG_FINGERPRINT,
            CANDIDATE_CONFIG_FINGERPRINT,
            BASE_CONFIG_FINGERPRINT,
        )

    def final(config_path, overrides, candidate_id):
        del config_path, candidate_id
        selection = json.loads((sweep_dir / "selection.json").read_text())
        assert selection["locked"] is True
        assert selection["final_status"] == "pending"
        events.append("test")
        run_directory = tmp_path / f"test-{overrides['algorithm.hidden_dim']}"
        run_directory.mkdir()
        return FinalRunResult(str(run_directory))

    result = run_sweep(
        sweep_dir,
        spec,
        run_child=child,
        run_final=final,
    )

    assert events == ["validation", "validation", "test"]
    selection = json.loads((sweep_dir / "selection.json").read_text())
    assert selection["validation_objective"].startswith("validation/")
    assert selection["final_status"] == "completed"
    assert result.final_run_directory == selection["final_run_directory"]


def test_locked_selection_is_rederived_from_child_records(tmp_path):
    config = _write_config(tmp_path)
    spec = _grid_spec(config)
    sweep = tmp_path / "tamper"
    run_sweep(
        sweep,
        spec,
        run_child=_successful_child(tmp_path / "children", []),
    )
    selection_path = sweep / "selection.json"
    selection = json.loads(selection_path.read_text())
    selection["aggregate_validation_value"] += 1.0
    selection_path.write_text(json.dumps(selection), encoding="utf-8")

    with pytest.raises(ValueError, match="locked sweep identity"):
        run_sweep(
            sweep,
            spec,
            run_child=_successful_child(tmp_path / "unused", []),
        )


def test_concurrent_sweep_controller_is_rejected(tmp_path):
    output = tmp_path / "locked"

    with _sweep_lock(output):
        with pytest.raises(RuntimeError, match="Another sweep controller"):
            with _sweep_lock(output):
                pass


def test_failed_final_requires_callback_to_resume(tmp_path):
    config = _write_config(tmp_path)
    spec = _grid_spec(
        config,
        parameters={"algorithm.hidden_dim": Grid((8,))},
        train_seeds=(1,),
        min_successful_seeds=1,
        candidate_count=1,
    )
    sweep = tmp_path / "failed-final"

    def fail_final(*_args):
        raise RuntimeError("final failed")

    with pytest.raises(RuntimeError, match="final failed"):
        run_sweep(
            sweep,
            spec,
            run_child=_successful_child(tmp_path / "children", []),
            run_final=fail_final,
        )

    with pytest.raises(RuntimeError, match="unfinished final run"):
        run_sweep(
            sweep,
            spec,
            run_child=_successful_child(tmp_path / "unused", []),
        )


def test_one_process_per_gpu_uses_fixed_visible_device_assignment(
    tmp_path: Path,
) -> None:
    config = _write_config(tmp_path)
    spec = SweepSpec(
        base_config_path=str(config),
        parameters={"algorithm.hidden_dim": Grid((8,))},
        train_seeds=(0, 1, 2, 3),
        constraint_mode="hard",
        feasibility_tolerance=1.0,
        seed_aggregation="mean",
        min_successful_seeds=4,
        candidate_count=1,
        sampler_seed=0,
        execution="one-process-per-gpu",
        gpu_devices=(0, 1),
    )

    run_sweep(tmp_path / "gpu-sweep", spec, run_child=_gpu_child)

    records = _records(tmp_path / "gpu-sweep" / "child_runs.jsonl")
    assert {record["seed"]: record["device"] for record in records} == {
        0: 0,
        1: 1,
        2: 0,
        3: 1,
    }
    assert [record["compilation_signature"] for record in records] == [
        "hems-a1-t8",
        "hems-a1-t8",
        "hems-a1-t8",
        "hems-a1-t8",
    ]


def test_repeated_random_candidates_share_one_gpu_child_run(tmp_path):
    spec = _grid_spec(
        _write_config(tmp_path),
        parameters={"algorithm.hidden_dim": Choice((8, 16))},
        train_seeds=(3,),
        min_successful_seeds=1,
        candidate_count=4,
        sampler_seed=5,  # Samples 16, 16, 8, 16: two distinct child runs.
        execution="one-process-per-gpu",
        gpu_devices=(0, 1),
        compilation_signature="hems-a1-t8",
    )
    run_sweep(tmp_path / "repeated-sweep", spec, run_child=_gpu_child)

    records = _records(tmp_path / "repeated-sweep" / "child_runs.jsonl")
    assert len(records) == 4
    assert all(record["status"] == "completed" for record in records)
    assert len({record["candidate_id"] for record in records}) == 4
    assert len({record["run_directory"] for record in records}) == 2
    assert {record["device"] for record in records} == {0, 1}
    for hidden_dim in (8, 16):
        repeated = [
            record for record in records
            if record["overrides"]["algorithm.hidden_dim"] == hidden_dim
        ]
        assert len({record["run_directory"] for record in repeated}) == 1
    run_sweep(tmp_path / "repeated-sweep", spec, run_child=_gpu_child)
    assert _records(tmp_path / "repeated-sweep" / "child_runs.jsonl") == records


def test_repeated_seed_groups_keep_valid_results_when_one_member_is_invalid(tmp_path):
    spec = _grid_spec(
        _write_config(tmp_path),
        parameters={"algorithm.hidden_dim": Choice((8,))},
        train_seeds=(3, 7),
        num_parallel_seeds=2,
        min_successful_seeds=1,
        candidate_count=3,
    )
    calls = []

    def run_one(*args):
        raise AssertionError("An explicit seed batch must use the batch callback.")

    def run_group(config_path, overrides, seeds, device):
        calls.append(seeds)
        directory = tmp_path / "shared-run"
        directory.mkdir()  # A second execution would fail rather than hide duplication.
        valid = ChildRunResult(
            str(directory), 1.0, 0.0, True, RUN_IDENTITY,
            DATASET_FINGERPRINT, CONFIG_FINGERPRINT,
            CANDIDATE_CONFIG_FINGERPRINT, BASE_CONFIG_FINGERPRINT,
            compilation_signature=spec.compilation_signature,
        )
        return (valid, replace(valid, validation_value=float("nan")))

    output = tmp_path / "sweep"
    selected = run_sweep(output, spec, run_child=run_one, run_seed_batch=run_group)
    records = _records(output / "child_runs.jsonl")
    assert calls == [(3, 7)]
    assert len(records) == 6
    assert all(record["status"] == "completed" for record in records if record["seed"] == 3)
    assert all(record["status"] == "failed" for record in records if record["seed"] == 7)
    assert selected.aggregate_validation_value == 1.0
    assert run_sweep(output, spec, run_child=run_one, run_seed_batch=run_group) == selected
    assert calls == [(3, 7)]
    assert _records(output / "child_runs.jsonl") == records


def test_sweep_spec_rejects_invalid_constraint_protocol(tmp_path: Path) -> None:
    config = _write_config(tmp_path)
    with pytest.raises(ValueError, match="constraint_mode"):
        _grid_spec(config, constraint_mode="penalty")
    with pytest.raises(ValueError, match="do not accept feasibility_tolerance"):
        _grid_spec(
            config,
            constraint_mode="soft",
            feasibility_tolerance=1e-3,
        )
