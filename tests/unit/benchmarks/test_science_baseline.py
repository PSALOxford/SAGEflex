from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import runpy
from statistics import mean, pstdev
from typing import Any, Callable

import jsonschema
import pytest

from sageflex.algorithm_tools.artifacts import (
    DatasetProvenance,
    NormalizationProvenance,
    REFERENCE_REPLAY_CLEAR_ENV_VARS,
    RunBundle,
    SeedRecord,
    SourceProvenance,
    _identity_config_document,
    fingerprint_json,
)
from sageflex.algorithm_tools.provenance import resolved_config_document
from sageflex.algorithm_tools.sweeps import (
    _compilation_signature,
    _sweep_config_fingerprints,
    load_sweep_spec,
)
from sageflex.algorithm_tools.sweeps import Grid
from sageflex.envs import DistNetEnv, HEMS, TransDistNetEnv
from sageflex.algorithm_tools.configuration import load_config


ROOT = Path(__file__).resolve().parents[3]
SCHEMA_PATH = ROOT / "benchmarks" / "science" / "science_baseline.schema.json"
SCIENCE_MODULE = runpy.run_path(
    str(ROOT / "benchmarks" / "science" / "export_baseline.py")
)
EXPORT_BASELINE = SCIENCE_MODULE["export_baseline"]

BASELINE_CASES = (
    (
        "hems-ippo-pilot-v1",
        "hems/ippo_pilot.py",
        "hems",
        "ippo",
        3e-4,
        "certified_fixture_only",
    ),
    (
        "distnet-prdl-mappo-pilot-v2",
        "distnet/prdl_mappo_pilot.py",
        "distnet",
        "prdl-mappo",
        5e-4,
        "pending",
    ),
    (
        "trans-distnet-prdl-mappo-pilot-v2",
        "trans_distnet/prdl_mappo_pilot.py",
        "trans_distnet",
        "prdl-mappo",
        1e-3,
        "pending",
    ),
)
ENVIRONMENT_CLASSES = {
    "hems": HEMS,
    "distnet": DistNetEnv,
    "trans_distnet": TransDistNetEnv,
}


@pytest.fixture(autouse=True)
def science_repository(tmp_path, monkeypatch):
    """Give each test a private repository root without bypassing RunBundle.open."""
    repository = tmp_path / "repository"
    definition = SCIENCE_MODULE["BASELINES"]["hems-ippo-pilot-v1"]
    config_path = repository / definition.config_path
    config_path.parent.mkdir(parents=True)
    config_path.write_bytes((ROOT / definition.config_path).read_bytes())
    monkeypatch.setitem(SCIENCE_MODULE, "REPOSITORY_ROOT", repository)
    monkeypatch.setitem(EXPORT_BASELINE.__globals__, "REPOSITORY_ROOT", repository)
    monkeypatch.setitem(
        SCIENCE_MODULE,
        "_require_repository_revision",
        lambda _commit: "d" * 64,
    )
    monkeypatch.setitem(
        EXPORT_BASELINE.__globals__,
        "_require_repository_revision",
        lambda _commit: "d" * 64,
    )
    return repository


def _export(bundle: Path) -> dict[str, Any]:
    return EXPORT_BASELINE(
        "hems-ippo-pilot-v1",
        bundle,
        uv_extra="cuda12",
    )


def _write_json(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )


def _network_kpis(
    observation_count: int,
    *,
    episode: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    magnitude_name = "cumulative_magnitude" if episode else "mean_episode_magnitude"
    return (
        {
            "applicable_events": observation_count,
            "frequency": 0.0,
            magnitude_name: 0.0,
            "violation_events": 0,
        },
        {
            "failure_count": 0,
            "failure_frequency": 0.0,
            "finite_residual_count": observation_count,
            "nonfinite_residual_count": 0,
            "observation_count": observation_count,
            "residual_max": 1e-6,
            "residual_mean": 5e-7,
        },
    )


def _aggregate(cost: float, observation_count: int) -> dict[str, Any]:
    _, solver = _network_kpis(observation_count)
    return {
        "episode_return_mean": -cost,
        "economic_cost_total": 2.0 * cost,
        "economic_cost_mean": cost,
        "economic_cost_median": cost,
        "economic_cost_std": 0.0,
        "normalized_constraint_violation_mean": 0.0,
        "episode_count": 2,
        "step_count": observation_count,
        "terminated_count": 2,
        "truncated_count": 0,
        "agent_constraints": {
            "soc_step": {
                "applicable_events": observation_count,
                "frequency": 0.0,
                "mean_episode_magnitude": 0.0,
                "mean_episode_normalized_magnitude": 0.0,
                "violation_events": 0,
            }
        },
        "global_constraints": {
            "substation": {
                "applicable_events": observation_count,
                "frequency": 0.0,
                "mean_episode_magnitude": 0.0,
                "mean_episode_normalized_magnitude": 0.0,
                "violation_events": 0,
            }
        },
        "solvers": {"network": solver},
    }


def _episode(cost: float, source_block_id: int, episode_index: int) -> dict[str, Any]:
    _, solver = _network_kpis(96, episode=True)
    return {
        "evaluation_seed": 314159,
        "episode_index": episode_index,
        "source_block_id": source_block_id,
        "timeline_start": source_block_id * 96,
        "timeline_end": (source_block_id + 1) * 96,
        "manifest_step": 1,
        "step_count": 96,
        "episode_return": -cost,
        "economic_cost": cost,
        "normalized_constraint_violation": 0.0,
        "terminated": True,
        "truncated": False,
        "agent_constraints": {
            "soc_step": {
                "applicable_events": 96,
                "frequency": 0.0,
                "cumulative_magnitude": 0.0,
                "normalized_cumulative_magnitude": 0.0,
                "violation_events": 0,
            }
        },
        "global_constraints": {
            "substation": {
                "applicable_events": 96,
                "frequency": 0.0,
                "cumulative_magnitude": 0.0,
                "normalized_cumulative_magnitude": 0.0,
                "violation_events": 0,
            }
        },
        "solvers": {"network": solver},
    }


def _runtime() -> dict[str, Any]:
    versions = {
        "sageflex": "0.1.0",
        "jax": "0.9.2",
        "jaxlib": "0.9.2",
        "numpy": "2.4.4",
        "flax": "0.10.7",
        "optax": "0.2.8",
        "grain": "0.2.18",
    }
    accelerator_versions = {
        "jax-cuda12-pjrt": "0.9.2",
        "jax-cuda12-plugin": "0.9.2",
    }
    return {
        "python": "3.12.12",
        "platform": "Linux-fixture",
        "packages": versions,
        "accelerator_packages": accelerator_versions,
        "accelerator_driver": {
            "version": "580.95.05",
            "source": "nvidia-smi",
            "reason": None,
        },
        "jax": {
            "backend": "gpu",
            "default_matmul_precision": "None",
            "default_prng_impl": "threefry2x32",
            "devices": [
                {
                    "id": 0,
                    "kind": "Fixture GPU",
                    "platform": "gpu",
                    "process_index": 0,
                }
            ],
            "enable_x64": False,
            "platform_version": "fixture-cuda",
        },
        "compile_environment": {"CUDA_VISIBLE_DEVICES": "0"},
        "forbidden_environment_variables": [],
        "uncaptured_numerical_environment_variables": [],
        "lockfile": {
            "path": "uv.lock",
            "sha256": "d" * 64,
            "locked_numerical_versions": {
                name: [version]
                for name, version in (versions | accelerator_versions).items()
            },
            "installed_deviations": {},
        },
    }


def _create_run(
    path: Path,
    *,
    config: dict[str, Any],
    seed: int,
    dataset: DatasetProvenance,
    source: SourceProvenance,
) -> RunBundle:
    return RunBundle.create(
        path,
        algorithm="ippo",
        environment={
            "environment_type": "sageflex.envs.hems:HEMS",
        },
        shapes={},
        normalization=NormalizationProvenance(
            parameters={},
            training_episode_ids=(0, 1, 2, 3),
        ),
        resolved_config=config,
        dataset=dataset,
        source=source,
        seeds=SeedRecord(
            training=seed,
            training_episode_order=20260801,
            evaluation_action=314159,
            evaluation_environment=314159,
            independent_run=seed,
            validation=tuple(config.get("validation_seeds", ())),
        ),
        runtime=deepcopy(_runtime()),
        details={"status": "completed"},
    )


def _make_sweep_bundle(tmp_path: Path) -> Path:
    del tmp_path
    definition = SCIENCE_MODULE["BASELINES"]["hems-ippo-pilot-v1"]
    repository = Path(SCIENCE_MODULE["REPOSITORY_ROOT"])
    bundle = repository / "sweeps" / "science-fixture"
    candidate_id = "candidate-0000-pilot"
    source = SourceProvenance(
        kind="git_checkout",
        commit="b" * 40,
        package_version=None,
        package_digest=None,
        dirty=False,
        tracked_patch_sha256=None,
        callables=(),
        reconstructable=True,
        non_reconstructable_reasons=(),
        captured_files={},
    )
    source_document = source.to_document()
    splits = {"train": [0, 1, 2, 3], "validation": [4, 5], "test": [6, 7]}
    portable_dataset = {
        "release_id": "fixture-data",
        "content_digest": "c" * 64,
        "portable": True,
        "split_episode_ids": splits,
        "profile_mapping": {},
    }
    dataset_fingerprint = fingerprint_json(portable_dataset)
    config_path = repository / definition.config_path
    loaded_base = resolved_config_document(load_config(str(config_path)))
    base_scientific_config = _identity_config_document(loaded_base)
    base_scientific_config.pop("seed")
    base_scientific_config.pop("learning_rate")
    spec = {
        "base_config_path": str(config_path),
        "parameters": {
            "algorithm.learning_rate": {
                "type": "grid",
                "values": [definition.learning_rate],
            }
        },
        "train_seeds": [3, 7, 11],
        "constraint_mode": "soft",
        "feasibility_tolerance": None,
        "validation_objective": "validation/episode_return_mean",
        "seed_aggregation": "mean",
        "direction": "maximize",
        "candidate_count": 1,
        "sampler_seed": 20260801,
        "execution": "sequential",
        "gpu_devices": [],
        "compilation_signature": None,
        "final_fit_data": "train_only",
        "tie_break": "candidate_id",
    }
    parent_lock = {
        "base_resolved_config_fingerprint": fingerprint_json(
            base_scientific_config
        ),
        "base_resolved_config": base_scientific_config,
        "dataset": portable_dataset,
        "dataset_fingerprint": dataset_fingerprint,
    }
    sweep_identity = {
        "format_version": "1.0.0",
        "base_config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "spec": spec,
        "context_identity": {
            "source": source_document,
            "parent_lock": parent_lock,
        },
    }
    sweep_id = fingerprint_json(sweep_identity)
    _write_json(
        bundle / "sweep.json",
        {
            **sweep_identity,
            "sweep_id": sweep_id,
        },
    )

    dataset = DatasetProvenance(
        release_id="fixture-data",
        content_digest="c" * 64,
        portable=True,
        local_cache_key="e" * 64,
        local_path="/local/fixture-data",
        split_episode_ids={
            name: tuple(episode_ids) for name, episode_ids in splits.items()
        },
    )
    child_records = []
    for seed in (3, 7, 11):
        config = deepcopy(loaded_base)
        config["seed"] = seed
        run = bundle / "runs" / f"{candidate_id}-seed-{seed}"
        opened = _create_run(
            run,
            config=config,
            seed=seed,
            dataset=dataset,
            source=source,
        )
        validation_value = -float(seed)
        validation_seeds = list(config["validation_seeds"])
        _write_json(
            run / "selection.json",
            {
                "schema_version": "1.0.0",
                "strategy": "validation",
                "constraint_mode": "soft",
                "rule": "maximize_episode_return",
                "split": "validation",
                "metric": "episode_return_mean",
                "direction": "maximize",
                "seed_aggregation": "mean",
                "validation_seeds": validation_seeds,
                "score": validation_value,
                "economic_cost_mean": float(seed),
                "normalized_constraint_violation": 0.0,
                "step": 1,
                "policy": "policies/selected.policy",
            },
        )
        _write_jsonl(
            run / "metrics.jsonl",
            [
                {
                    "schema_version": "1.0.0",
                    "kind": "evaluation",
                    "split": "validation",
                    "step": 1,
                    "sample_count": 192,
                    "seed": validation_seed,
                    "episode_ids": [4, 5],
                    "metrics": {
                        "episode_return_mean": validation_value,
                        "economic_cost_mean": float(seed),
                        "normalized_constraint_violation_mean": 0.0,
                    },
                    "wall_time_seconds": 0.1,
                    "evaluation_id": None,
                }
                for validation_seed in validation_seeds
            ],
        )
        candidate_fingerprint, base_fingerprint = _sweep_config_fingerprints(
            run,
            training_seed=seed,
            sweep_paths=(("learning_rate",),),
        )
        child_records.append(
            {
                "sweep_id": sweep_id,
                "child_id": f"{candidate_id}-seed-{seed}",
                "candidate_id": candidate_id,
                "seed": seed,
                "device": None,
                "overrides": {
                    "algorithm.learning_rate": definition.learning_rate
                },
                "constraint_mode": "soft",
                "feasibility_tolerance": None,
                "status": "completed",
                "run_directory": str(run),
                "validation_objective": "validation/episode_return_mean",
                "validation_value": validation_value,
                "normalized_constraint_violation": 0.0,
                "feasible": None,
                "compilation_signature": _compilation_signature(run),
                "run_identity": opened.identity.fingerprint,
                "dataset_fingerprint": opened.identity.dataset_fingerprint,
                "config_fingerprint": opened.identity.config_fingerprint,
                "candidate_config_fingerprint": candidate_fingerprint,
                "base_config_fingerprint": base_fingerprint,
                "error": None,
            }
        )
    _write_jsonl(bundle / "child_runs.jsonl", child_records)
    validation_mean = mean(record["validation_value"] for record in child_records)
    compilation_signatures = sorted(
        {record["compilation_signature"] for record in child_records}
    )
    config_fingerprints = sorted(
        {record["config_fingerprint"] for record in child_records}
    )
    candidate_config_fingerprint = child_records[0][
        "candidate_config_fingerprint"
    ]
    base_config_fingerprint = child_records[0]["base_config_fingerprint"]
    _write_json(
        bundle / "selection.json",
        {
            "format_version": "1.0.0",
            "sweep_id": sweep_id,
            "candidate_id": candidate_id,
            "locked": True,
            "final_status": "completed",
            "final_error": None,
            "successful_seeds": [3, 7, 11],
            "dataset_fingerprint": dataset_fingerprint,
            "constraint_mode": "soft",
            "feasibility_tolerance": None,
            "validation_objective": "validation/episode_return_mean",
            "direction": "maximize",
            "seed_aggregation": "mean",
            "aggregate_validation_value": validation_mean,
            "aggregate_normalized_constraint_violation": 0.0,
            "feasible": None,
            "compilation_signatures": compilation_signatures,
            "config_fingerprints": config_fingerprints,
            "candidate_config_fingerprint": candidate_config_fingerprint,
            "base_config_fingerprint": base_config_fingerprint,
            "tie_break": "candidate_id",
            "overrides": {"algorithm.learning_rate": definition.learning_rate},
            "final_run_directory": str(
                bundle / "final_runs" / f"final-{candidate_id}-seed-3"
            ),
        },
    )
    _write_jsonl(
        bundle / "candidates.jsonl",
        [
            {
                "sweep_id": sweep_id,
                "candidate_id": candidate_id,
                "status": "eligible",
                "selected": True,
                "successful_seeds": [3, 7, 11],
                "overrides": {"algorithm.learning_rate": definition.learning_rate},
                "validation_objective": "validation/episode_return_mean",
                "seed_aggregation": "mean",
                "aggregate_validation_value": validation_mean,
                "aggregate_normalized_constraint_violation": 0.0,
                "feasible": None,
                "compilation_signatures": compilation_signatures,
                "config_fingerprints": config_fingerprints,
                "candidate_config_fingerprint": candidate_config_fingerprint,
                "base_config_fingerprint": base_config_fingerprint,
            }
        ],
    )
    costs = {3: 1.0, 7: 2.0, 11: 4.0}
    final_records = []
    for seed, cost in costs.items():
        run = bundle / "final_runs" / f"final-{candidate_id}-seed-{seed}"
        config = deepcopy(loaded_base)
        config["seed"] = seed
        opened = _create_run(
            run,
            config=config,
            seed=seed,
            dataset=dataset,
            source=source,
        )
        selected_policy = "policies/selected.policy"
        (run / selected_policy).write_bytes(b"fixture policy")
        _write_json(run / "selection.json", {"policy": selected_policy})
        aggregate = _aggregate(cost, 192)
        episodes = [_episode(cost, source_id, index) for index, source_id in enumerate((6, 7))]
        protocol = {
            "schema_version": "1.0.0",
            "mode": "independent",
            "constraint_mode": "soft",
            "deterministic": True,
            "information_set": "current_observation",
            "requested_max_episodes": None,
            "nominal_reset": False,
            "evaluation_seeds": [314159],
            "selected_policy": selected_policy,
            "selected_policy_sha256": hashlib.sha256(
                b"fixture policy"
            ).hexdigest(),
            "episodes_by_seed": [
                {
                    "seed": 314159,
                    "episodes": [
                        {
                            name: episode[name]
                            for name in (
                                "episode_index",
                                "source_block_id",
                                "timeline_start",
                                "timeline_end",
                                "manifest_step",
                            )
                        }
                        for episode in episodes
                    ],
                }
            ],
        }
        evaluation = {
            "schema_version": "1.1.0",
            "protocol_id": fingerprint_json(protocol),
            "protocol": protocol,
            "run_identity": opened.identity.to_document(),
            "deterministic": True,
            "mode": "independent",
            "constraint_mode": "soft",
            "information_set": "current_observation",
            "kpi_denominator_policy": SCIENCE_MODULE["KPI_DENOMINATOR_POLICY"],
            "evaluation_seeds": [314159],
            "aggregate": aggregate,
            "per_seed": [
                {
                    "seed": 314159,
                    "aggregate": aggregate,
                    "episodes": episodes,
                    "wall_time_seconds": 0.2,
                }
            ],
            "wall_time_seconds": 0.2,
        }
        evaluation_id = SCIENCE_MODULE["evaluation_report_fingerprint"](evaluation)
        evaluation["evaluation_id"] = evaluation_id
        _write_json(
            run / "evaluation.json",
            evaluation,
        )
        _write_json(run / "evaluations" / f"{evaluation_id}.json", evaluation)
        _mutate_json(
            run / "metadata.json",
            lambda document: document["details"].update(
                last_evaluation={
                    "status": "completed",
                    "evaluation_id": evaluation_id,
                    "report": f"evaluations/{evaluation_id}.json",
                    "mode": "independent",
                    "deterministic": True,
                    "evaluation_seeds": [314159],
                    "episode_count": 2,
                }
            ),
        )
        final_records.append(
            {
                "run_directory": str(run),
                "run_identity": opened.identity.fingerprint,
                "training_seed": seed,
                "evaluation_report": str(run / "evaluation.json"),
                "episode_count": 2,
                "economic_cost_mean": cost,
            }
        )
    cost_values = list(costs.values())
    _write_json(
        bundle / "final_evaluations.json",
        {
            "sweep_id": sweep_id,
            "candidate_id": candidate_id,
            "test_opened_after_selection_lock": True,
            "final_fit": {
                "training_seeds": [3, 7, 11],
                "data_policy": "train_only",
                "validation_fraction": 0.25,
                "split_episode_ids": splits,
            },
            "aggregate": {
                "run_count": 3,
                "economic_cost_mean": mean(cost_values),
                "economic_cost_std": pstdev(cost_values),
            },
            "runs": final_records,
        },
    )
    return bundle


@pytest.mark.parametrize(
    (
        "baseline_id",
        "filename",
        "environment_id",
        "algorithm",
        "learning_rate",
        "differentiability",
    ),
    BASELINE_CASES,
)
def test_science_configs_declare_practical_pilot_intent(
    baseline_id: str,
    filename: str,
    environment_id: str,
    algorithm: str,
    learning_rate: float,
    differentiability: str,
):
    config_path = ROOT / "conf" / "baselines" / filename
    module = runpy.run_path(str(config_path))
    config = load_config(str(config_path))
    intent = module["SCIENCE_INTENT"]

    assert intent == {
        "baseline_id": baseline_id,
        "budget_tier": "practical_pilot",
        "claim": "protocol calibration; convergence is not claimed",
        "differentiability": differentiability,
    }
    assert config.environment is ENVIRONMENT_CLASSES[environment_id]
    assert config.algorithm.name == algorithm
    assert config.learning_rate == learning_rate
    assert config.training_episode_order_seed == 20260801
    assert config.validation_fraction == 0.25
    assert config.test_fraction == 0.25
    assert config.tracking_mode == "disabled"
    assert config.tracking_entity is None
    if environment_id == "trans_distnet":
        environment_parameters = config.environment_options["environment_parameters"]
        assert environment_parameters.feeder_base_load_scale == 0.2
        assert environment_parameters.distribution_derivative == "implicit"


@pytest.mark.parametrize(("_baseline_id", "filename", "_env", "_algorithm", "learning_rate", "_diff"), BASELINE_CASES)
def test_science_sweeps_use_three_fresh_final_fits(
    _baseline_id: str,
    filename: str,
    _env: str,
    _algorithm: str,
    learning_rate: float,
    _diff: str,
):
    spec = load_sweep_spec(ROOT / "conf" / "sweeps" / "baselines" / filename)

    assert spec.train_seeds == (3, 7, 11)
    assert spec.parameters == {"algorithm.learning_rate": Grid((learning_rate,))}
    assert spec.candidate_count == 1
    expected_objective = (
        "validation/episode_return_mean"
        if _algorithm == "ippo"
        else "validation/economic_cost_mean"
    )
    assert spec.validation_objective == expected_objective
    assert spec.constraint_mode == (
        "soft" if _algorithm == "ippo" else "hard"
    )
    assert spec.final_fit_data == "train_only"
    assert spec.execution == "sequential"


def test_science_schema_is_valid():
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.validators.validator_for(schema).check_schema(schema)


def test_exporter_rejects_bundle_outside_repository(tmp_path):
    outside = tmp_path / "outside-sweep"
    outside.mkdir()

    with pytest.raises(ValueError, match="inside the repository root"):
        _export(outside)


def test_exporter_preserves_raw_seed_rows_and_population_statistics(
    tmp_path,
):
    bundle = _make_sweep_bundle(tmp_path)

    document = _export(bundle)

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.validators.validator_for(schema)(schema).validate(document)
    assert [row["training_seed"] for row in document["rows"]] == [3, 7, 11]
    assert [row["economic_cost_mean"] for row in document["rows"]] == [1.0, 2.0, 4.0]
    assert document["aggregate"]["economic_cost_mean"] == {
        "mean": mean((1.0, 2.0, 4.0)),
        "population_std": pstdev((1.0, 2.0, 4.0)),
    }
    assert document["source"] == {
        "commit": "b" * 40,
        "dirty": False,
        "tracked_patch_sha256": None,
    }
    assert document["dataset"]["split_episode_ids"] == {
        "train": [0, 1, 2, 3],
        "validation": [4, 5],
        "test": [6, 7],
    }
    assert document["runtime"]["packages"]["jax"] == "0.9.2"
    expected_command = ["env"]
    for name in REFERENCE_REPLAY_CLEAR_ENV_VARS:
        if name != "CUDA_VISIBLE_DEVICES":
            expected_command.extend(("-u", name))
    expected_command.extend(
        [
            "CUDA_VISIBLE_DEVICES=0",
            "uv",
            "run",
            "--isolated",
            "--locked",
            "--extra",
            "cuda12",
            "sageflex",
            "sweep",
            "conf/sweeps/baselines/hems/ippo_pilot.py",
            "--output",
            "sweeps/science-fixture",
        ]
    )
    assert document["command"] == expected_command
    assert "LD_LIBRARY_PATH" in document["command"]
    assert "PJRT_NAMES_AND_LIBRARY_PATHS" in document["command"]
    assert all(
        row["solvers"]["network"]["failure_count"] == 0
        for row in document["rows"]
    )
    assert all("soc_step" in row["agent_constraints"] for row in document["rows"])
    assert all("substation" in row["global_constraints"] for row in document["rows"])
    assert all(
        "network_failure" not in row["global_constraints"]
        for row in document["rows"]
    )
    for run in bundle.glob("final_runs/*"):
        assert RunBundle.open(run).identity.fingerprint in {
            row["run_identity"] for row in document["rows"]
        }
    serialized = json.dumps(document)
    for private_key in (
        "hostname",
        "local_path",
        "local_cache_key",
        "run_directory",
        "evaluation_report",
    ):
        assert f'"{private_key}":' not in serialized
    assert "/local/fixture-data" not in serialized


def _mutate_json(path: Path, mutation: Callable[[dict[str, Any]], None]) -> None:
    document = json.loads(path.read_text(encoding="utf-8"))
    mutation(document)
    _write_json(path, document)


def _refresh_sweep_id(bundle: Path) -> None:
    sweep = json.loads((bundle / "sweep.json").read_text(encoding="utf-8"))
    sweep["sweep_id"] = fingerprint_json(
        {
            name: sweep[name]
            for name in (
                "format_version",
                "base_config_sha256",
                "spec",
                "context_identity",
            )
        }
    )
    _write_json(bundle / "sweep.json", sweep)


@pytest.mark.parametrize(
    ("artifact", "mutation", "message"),
    (
        (
            "selection.json",
            lambda document: document.update(final_status="pending"),
            "final status mismatch",
        ),
        (
            "final_evaluations.json",
            lambda document: document["runs"].pop(),
            "exactly three final runs",
        ),
    ),
)
def test_exporter_rejects_incomplete_sweeps(
    tmp_path,
    artifact: str,
    mutation: Callable[[dict[str, Any]], None],
    message: str,
):
    bundle = _make_sweep_bundle(tmp_path)
    _mutate_json(bundle / artifact, mutation)

    with pytest.raises(ValueError, match=message):
        _export(bundle)


def test_exporter_rejects_nonfinite_metrics(tmp_path):
    bundle = _make_sweep_bundle(tmp_path)
    evaluation = bundle / "final_runs" / "final-candidate-0000-pilot-seed-7" / "evaluation.json"
    _mutate_json(
        evaluation,
        lambda document: document["aggregate"].update(economic_cost_mean=math.nan),
    )

    with pytest.raises(ValueError, match="Non-finite JSON constant"):
        _export(bundle)


def test_exporter_rejects_unbound_final_run_identity(tmp_path):
    bundle = _make_sweep_bundle(tmp_path)
    _mutate_json(
        bundle / "final_evaluations.json",
        lambda document: document["runs"][0].update(run_identity="f" * 64),
    )

    with pytest.raises(ValueError, match="run identity mismatch"):
        _export(bundle)


def test_exporter_rejects_unbound_evaluation_protocol(tmp_path):
    bundle = _make_sweep_bundle(tmp_path)
    evaluation = (
        bundle
        / "final_runs"
        / "final-candidate-0000-pilot-seed-3"
        / "evaluation.json"
    )
    _mutate_json(
        evaluation,
        lambda document: document["protocol"].update(requested_max_episodes=1),
    )

    with pytest.raises(ValueError, match="protocol fingerprint mismatch"):
        _export(bundle)


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("schema_version", "0.9.0"),
        ("mode", "shared"),
        ("deterministic", False),
        ("evaluation_seeds", [1]),
    ),
)
def test_exporter_rejects_invalid_evaluation_contract(tmp_path, field, value):
    bundle = _make_sweep_bundle(tmp_path)
    evaluation = (
        bundle
        / "final_runs"
        / "final-candidate-0000-pilot-seed-3"
        / "evaluation.json"
    )
    _mutate_json(evaluation, lambda document: document.update({field: value}))

    with pytest.raises(ValueError, match=rf"evaluation {field} mismatch"):
        _export(bundle)


def test_exporter_rejects_non_test_episode_ids(tmp_path):
    bundle = _make_sweep_bundle(tmp_path)
    evaluation = (
        bundle
        / "final_runs"
        / "final-candidate-0000-pilot-seed-7"
        / "evaluation.json"
    )
    def change_episode(document):
        document["per_seed"][0]["episodes"][0]["source_block_id"] = 0
        document["evaluation_id"] = SCIENCE_MODULE["evaluation_report_fingerprint"](document)

    _mutate_json(evaluation, change_episode)

    with pytest.raises(ValueError, match="exact test episode IDs mismatch"):
        _export(bundle)


def test_exporter_rejects_replaced_policy_artifact(tmp_path):
    bundle = _make_sweep_bundle(tmp_path)
    policy = (
        bundle
        / "final_runs"
        / "final-candidate-0000-pilot-seed-11"
        / "policies"
        / "selected.policy"
    )
    policy.write_bytes(b"replacement policy")

    with pytest.raises(ValueError, match="selected policy bytes mismatch"):
        _export(bundle)


def test_exporter_revalidates_child_validation_metric(tmp_path):
    bundle = _make_sweep_bundle(tmp_path)
    child_selection = (
        bundle / "runs" / "candidate-0000-pilot-seed-3" / "selection.json"
    )
    _mutate_json(child_selection, lambda document: document.update(score=999.0))

    with pytest.raises(ValueError, match="validation metric record"):
        _export(bundle)


def test_exporter_rejects_mixed_source_commits(tmp_path):
    bundle = _make_sweep_bundle(tmp_path)
    source = bundle / "final_runs" / "final-candidate-0000-pilot-seed-7" / "source.json"
    _mutate_json(source, lambda document: document["source"].update(commit="e" * 40))

    with pytest.raises(ValueError, match="source_fingerprint"):
        _export(bundle)


def test_exporter_rejects_mixed_lockfiles(tmp_path):
    bundle = _make_sweep_bundle(tmp_path)
    metadata = bundle / "final_runs" / "final-candidate-0000-pilot-seed-7" / "metadata.json"
    _mutate_json(
        metadata,
        lambda document: document["runtime"]["lockfile"].update(sha256="f" * 64),
    )

    with pytest.raises(ValueError, match="mixed runtime/lock/hardware mismatch"):
        _export(bundle)


def test_exporter_rejects_mixed_datasets_and_splits(tmp_path):
    bundle = _make_sweep_bundle(tmp_path)
    dataset = bundle / "final_runs" / "final-candidate-0000-pilot-seed-11" / "dataset.json"
    _mutate_json(
        dataset,
        lambda document: document["dataset"]["split_episode_ids"].update(test=[7, 8]),
    )

    with pytest.raises(ValueError, match="dataset_fingerprint"):
        _export(bundle)


def test_exporter_rejects_any_network_failure(tmp_path):
    bundle = _make_sweep_bundle(tmp_path)
    evaluation = bundle / "final_runs" / "final-candidate-0000-pilot-seed-3" / "evaluation.json"

    def add_legacy_network_failure(document):
        network_failure, _ = _network_kpis(
            document["aggregate"]["step_count"]
        )
        network_failure["violation_events"] = 1
        document["aggregate"]["global_constraints"][
            "network_failure"
        ] = network_failure

    _mutate_json(evaluation, add_legacy_network_failure)

    with pytest.raises(ValueError, match="contains a network failure"):
        _export(bundle)


def test_exporter_rejects_any_component_solver_failure(tmp_path):
    bundle = _make_sweep_bundle(tmp_path)
    evaluation = (
        bundle
        / "final_runs"
        / "final-candidate-0000-pilot-seed-3"
        / "evaluation.json"
    )

    def add_failed_component_solver(document):
        solver = dict(document["aggregate"]["solvers"]["network"])
        solver.update(failure_count=1, failure_frequency=0.01)
        document["aggregate"]["solvers"]["distribution"] = solver

    _mutate_json(evaluation, add_failed_component_solver)

    with pytest.raises(ValueError, match="distribution solver failure"):
        _export(bundle)


def test_exporter_rejects_lockfile_deviations(tmp_path):
    bundle = _make_sweep_bundle(tmp_path)
    metadata = bundle / "final_runs" / "final-candidate-0000-pilot-seed-3" / "metadata.json"
    _mutate_json(
        metadata,
        lambda document: document["runtime"]["lockfile"].update(
            installed_deviations={"jax": {"installed": "x", "locked": ["y"]}}
        ),
    )

    with pytest.raises(ValueError, match="lockfile deviations"):
        _export(bundle)


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("forbidden_environment_variables", ["LD_LIBRARY_PATH"]),
        ("uncaptured_numerical_environment_variables", ["JAX_FUTURE_FLAG"]),
        ("forbidden_environment_variables", None),
    ),
)
def test_exporter_rejects_uncontrolled_runtime_environment(
    tmp_path,
    field: str,
    value: object,
):
    bundle = _make_sweep_bundle(tmp_path)
    metadata = (
        bundle
        / "final_runs"
        / "final-candidate-0000-pilot-seed-3"
        / "metadata.json"
    )
    _mutate_json(
        metadata,
        lambda document: document["runtime"].update({field: value}),
    )

    with pytest.raises(ValueError, match=field):
        _export(bundle)


def test_exporter_rejects_online_base_tracking(tmp_path, monkeypatch):
    bundle = _make_sweep_bundle(tmp_path)

    def load_online_config(path: str):
        config = load_config(path)
        return replace(config, tracking_mode="online", tracking_entity="fixture")

    monkeypatch.setattr(
        "sageflex.algorithm_tools.configuration.load_config",
        load_online_config,
    )

    with pytest.raises(ValueError, match="base config tracking mode"):
        _export(bundle)


def test_exporter_rejects_online_selection_child_tracking(tmp_path):
    bundle = _make_sweep_bundle(tmp_path)
    resolved_config = (
        bundle
        / "runs"
        / "candidate-0000-pilot-seed-3"
        / "resolved_config.json"
    )
    _mutate_json(
        resolved_config,
        lambda document: document["config"].update(
            tracking_mode="online",
            tracking_entity="fixture",
        ),
    )

    with pytest.raises(ValueError, match="selection child tracking mode"):
        _export(bundle)


def test_exporter_rejects_dirty_source(tmp_path):
    bundle = _make_sweep_bundle(tmp_path)
    _mutate_json(
        bundle / "sweep.json",
        lambda document: document["context_identity"]["source"].update(dirty=True),
    )
    _refresh_sweep_id(bundle)

    with pytest.raises(ValueError, match="clean Git checkout"):
        _export(bundle)


def test_exporter_rejects_non_gpu_runtime(tmp_path):
    bundle = _make_sweep_bundle(tmp_path)
    metadata = bundle / "final_runs" / "final-candidate-0000-pilot-seed-3" / "metadata.json"
    _mutate_json(
        metadata,
        lambda document: document["runtime"]["jax"].update(backend="cpu"),
    )

    with pytest.raises(ValueError, match="science JAX backend mismatch"):
        _export(bundle)


def test_exporter_requires_exact_core_package_set(tmp_path):
    bundle = _make_sweep_bundle(tmp_path)
    metadata = (
        bundle
        / "final_runs"
        / "final-candidate-0000-pilot-seed-3"
        / "metadata.json"
    )

    def replace_jax(document):
        runtime = document["runtime"]
        runtime["packages"]["scipy"] = runtime["packages"].pop("jax")
        runtime["lockfile"]["locked_numerical_versions"]["scipy"] = ["0.9.2"]

    _mutate_json(metadata, replace_jax)

    with pytest.raises(ValueError, match="core numerical package set mismatch"):
        _export(bundle)


def test_exporter_retains_unavailable_driver_reason(tmp_path):
    bundle = _make_sweep_bundle(tmp_path)
    for metadata in bundle.glob("**/metadata.json"):
        _mutate_json(
            metadata,
            lambda document: document["runtime"].update(
                accelerator_driver={
                    "version": None,
                    "source": None,
                    "reason": "nvidia-smi is unavailable in the run container",
                }
            ),
        )

    document = _export(bundle)

    assert document["runtime"]["accelerator_driver"] == {
        "version": None,
        "source": None,
        "reason": "nvidia-smi is unavailable in the run container",
    }


def test_exporter_requires_the_canonical_cuda_extra(tmp_path):
    bundle = _make_sweep_bundle(tmp_path)

    with pytest.raises(ValueError, match="science uv extra mismatch"):
        EXPORT_BASELINE(
            "hems-ippo-pilot-v1",
            bundle,
            uv_extra="cpu",
        )
