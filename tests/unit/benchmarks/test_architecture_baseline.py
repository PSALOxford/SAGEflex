import copy
import hashlib
import json
import os
from pathlib import Path
import runpy
import shlex
import subprocess
import sys
from types import SimpleNamespace

import jsonschema
import pytest


REPOSITORY_ROOT = Path(__file__).parents[3]
BENCHMARK_DIR = REPOSITORY_ROOT / "benchmarks" / "architecture"
BASELINE_DIR = BENCHMARK_DIR / "baselines"
BASELINE_PATHS = tuple(sorted(BASELINE_DIR.glob("*.json")))
BENCHMARK_SCRIPT = BENCHMARK_DIR / "benchmark_runtime.py"
RENDER_SCRIPT = BENCHMARK_DIR / "render_benchmark_docs.py"


def _dataset_payloads():
    root = "src/sageflex/data/envs/example_device_data"
    groups = {
        name: {
            "file": f"{name}.csv",
            "id_column": "device_id",
            "signals": {"signal": "signal__unitless"},
        }
        for name in ("agent", "demand", "heat_pump", "solar")
    }
    manifest = {
        "schema_version": "0.2.0",
        "dataset_id": "example-device-data",
        "time_axis": {"column": "time_idx", "step": 1},
        "groups": groups,
    }
    payloads = {
        f"{root}/manifest.json": json.dumps(manifest, sort_keys=True).encode(),
    }
    payloads.update(
        {
            f"{root}/{name}.csv": b"time_idx,device_id,signal__unitless\n0,0,1\n"
            for name in groups
        }
    )
    return payloads


def _set_canonical_command(document, output_path):
    record = document["records"][0]
    accelerator = record["accelerator_extra"] or "cpu"
    module = runpy.run_path(str(BENCHMARK_SCRIPT))
    record["command"] = module["_canonical_runtime_command"](
        accelerator=accelerator,
        label=record["label"],
        config_path=record["config_path"],
        output_path=output_path,
        environment=record["runtime"]["compile_environment"],
        profile_cache_state="cold",
    )


def _attach_run_bundle_evidence(document, output_path):
    from sageflex.experiments.artifacts import (
        DatasetProvenance,
        NormalizationProvenance,
        SourceProvenance,
        build_run_identity,
    )

    record = document["records"][0]
    module = runpy.run_path(str(BENCHMARK_SCRIPT))
    payloads = _dataset_payloads()
    dataset_files = [
        {
            "label": label,
            "path": path,
            "size": len(payloads[path]),
            "sha256": hashlib.sha256(payloads[path]).hexdigest(),
        }
        for label, path in (
            ("manifest", "src/sageflex/data/envs/example_device_data/manifest.json"),
            ("agent", "src/sageflex/data/envs/example_device_data/agent.csv"),
            ("demand", "src/sageflex/data/envs/example_device_data/demand.csv"),
            (
                "heat_pump",
                "src/sageflex/data/envs/example_device_data/heat_pump.csv",
            ),
            ("solar", "src/sageflex/data/envs/example_device_data/solar.csv"),
        )
    ]
    dataset_digest = module["_portable_dataset_digest"](
        [(item["label"], payloads[item["path"]]) for item in dataset_files]
    )
    record["dataset_content_digest"] = dataset_digest
    config = {
        "algorithm": "ippo",
        "episodes_per_batch": 500,
        "num_envstep_per_update": 96,
        "profile_data": {
            "path": "../src/sageflex/data/envs/example_device_data",
            "shared": {
                "agent": True,
                "demand": True,
                "heat_pump": True,
                "solar": True,
            },
        },
        "tracking_mode": "disabled",
    }
    environment = {"layout": {"num_agents": 3}}
    shapes = {
        "layout": {"num_agents": 3},
        "episode_batch": {
            name: {"signal": {"dtype": "float32", "shape": [500, 1, 96]}}
            for name in ("agent", "demand", "heat_pump", "solar")
        },
    }
    normalization = NormalizationProvenance(
        parameters={},
        training_episode_ids=(0,),
    )
    dataset = DatasetProvenance(
        release_id="example-device-data",
        content_digest=dataset_digest,
        portable=True,
        local_cache_key="test-cache-key",
        local_path="src/sageflex/data/envs/example_device_data",
        split_episode_ids={"train": (0,)},
    )
    source = SourceProvenance(
        kind="git_checkout",
        commit=record["source"]["commit"],
        package_version=None,
        package_digest=None,
        dirty=record["source"]["dirty_worktree"],
        tracked_patch_sha256=None,
        callables=(),
        reconstructable=True,
        non_reconstructable_reasons=(),
        captured_files={"config.py": record["config_sha256"]},
    )
    identity = build_run_identity(
        "ippo",
        environment,
        shapes,
        normalization,
        config,
        dataset,
        source,
    )
    metadata = {
        "schema_version": "1.0.0",
        "checkpoint_format_version": "1.0.0",
        "policy_format_version": "1.0.0",
        "algorithm": "ippo",
        "identity": identity.to_document(),
        "environment": environment,
        "shapes": shapes,
        "normalization": normalization.to_document(),
        "seeds": {
            "training": 1,
            "data_split": 2,
            "evaluation_action": 3,
            "evaluation_environment": 4,
            "independent_run": 5,
        },
        "runtime": copy.deepcopy(record["runtime"]),
        "details": {
            "status": "completed",
            "resumed": False,
            "source_config_path": record["config_path"],
            "compile_seconds": 10.0,
            "steady_seconds": 25.0,
            "completed_updates": 500,
            "sample_count": 24_000_000,
            "profile_cache_hit": False,
            "data_storage": "memory",
            "host_compact_bytes": 15_360,
            "episode_batch_bytes": 960_000,
        },
    }
    evidence = {
        "metadata": metadata,
        "resolved_config": {"schema_version": "1.0.0", "config": config},
        "dataset": {
            "schema_version": "1.0.0",
            "dataset": dataset.to_document(),
        },
        "source": {
            "schema_version": "1.0.0",
            "source": source.to_document(),
        },
        "measurement": {
            "label": record["label"],
            "config_path": record["config_path"],
            "output_path": output_path,
            "accelerator_extra": record["accelerator_extra"],
            "profile_cache_state": "cold",
            "wall_seconds": 45.0,
            "peak_rss_kib": 1_000_000,
            "gpu_memory": copy.deepcopy(record["metrics"]["gpu_memory"]),
            "machine": copy.deepcopy(record["machine"]),
        },
        "dataset_files": dataset_files,
    }
    record["runtime"] = copy.deepcopy(metadata["runtime"])
    record["run_identity"] = identity.fingerprint
    record["run_bundle_evidence"] = evidence
    record["run_bundle_evidence_sha256"] = module["fingerprint_json"](evidence)
    record["metrics"] = copy.deepcopy(module["_metrics_from_evidence"](evidence))


def _rehash_evidence(document):
    module = runpy.run_path(str(BENCHMARK_SCRIPT))
    record = document["records"][0]
    record["run_bundle_evidence_sha256"] = module["fingerprint_json"](
        record["run_bundle_evidence"]
    )


def _sync_runtime_evidence(document):
    record = document["records"][0]
    record["run_bundle_evidence"]["metadata"]["runtime"] = copy.deepcopy(
        record["runtime"]
    )
    _rehash_evidence(document)


def _sync_metrics_from_evidence(document):
    module = runpy.run_path(str(BENCHMARK_SCRIPT))
    record = document["records"][0]
    record["metrics"] = copy.deepcopy(
        module["_metrics_from_evidence"](record["run_bundle_evidence"])
    )
    _rehash_evidence(document)


def _phase_seven_runtime_document():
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
    document = {
        "schema_version": "sageflex-architecture-baseline-0.2",
        "generated_at": "2026-08-01T00:00:00+00:00",
        "records": [
            {
                "kind": "runtime",
                "label": "Phase 7 GPU HEMS",
                "config_path": "conf/ippo_hems.py",
                "config_sha256": "c" * 64,
                "run_identity": "d" * 64,
                "dataset_content_digest": "e" * 64,
                "accelerator_extra": "cuda12",
                "run_status": "completed",
                "source": {
                    "commit": "a" * 40,
                    "dirty_worktree": False,
                },
                "machine": {
                    "platform": "Linux-test",
                    "python": "3.12.12",
                    "cpu": "x86_64",
                    "accelerator": {
                        "backend": "gpu",
                        "name": "Test GPU",
                        "index": 0,
                    },
                },
                "command": [],
                "metrics": {
                    "jit_seconds": 10.0,
                    "steady_state_seconds": 25.0,
                    "wall_seconds": 45.0,
                    "updates": 500,
                    "logical_agents": 3,
                    "episodes_per_batch": 500,
                    "episode_steps_per_update": 96,
                    "environment_steps_per_update": 48_000,
                    "environment_steps": 24_000_000,
                    "environment_steps_per_second": 960_000.0,
                    "peak_rss_kib": 1_000_000,
                    "host_compact_bytes": 15_360,
                    "accelerator_batch_bytes": 960_000,
                    "profile_cache_hit": False,
                    "data_storage": "memory",
                    "gpu_memory": {
                        "status": "measured",
                        "peak_bytes_in_use": 100_000_000,
                        "peak_bytes_reserved": 0,
                        "bytes_limit": 48_000_000_000,
                        "reason": None,
                    },
                },
                "runtime": {
                    "python": "3.12.12",
                    "platform": "Linux-test",
                    "packages": versions,
                    "accelerator_packages": accelerator_versions,
                    "jax": {
                        "backend": "gpu",
                        "enable_x64": False,
                        "default_matmul_precision": "None",
                        "default_prng_impl": "threefry2x32",
                        "platform_version": "PJRT C API cuda 12.9",
                        "devices": [
                            {
                                "id": 0,
                                "platform": "gpu",
                                "kind": "Test GPU",
                                "process_index": 0,
                            }
                        ],
                    },
                    "accelerator_driver": {
                        "version": "610.43.02",
                        "source": "nvidia-smi",
                        "reason": None,
                    },
                    "compile_environment": {
                        "CUDA_VISIBLE_DEVICES": "0",
                        "CUDA_CACHE_DISABLE": "1",
                        "JAX_ENABLE_COMPILATION_CACHE": "false",
                    },
                    "forbidden_environment_variables": [],
                    "uncaptured_numerical_environment_variables": [],
                    "lockfile": {
                        "path": "uv.lock",
                        "sha256": "b" * 64,
                        "locked_numerical_versions": {
                            name: [version]
                            for name, version in (
                                versions | accelerator_versions
                            ).items()
                        },
                        "installed_deviations": {},
                    },
                },
            }
        ],
    }
    output_path = "benchmarks/architecture/baselines/phase7-gpu-hems.json"
    _attach_run_bundle_evidence(document, output_path)
    _set_canonical_command(document, output_path)
    return document


def _phase_seven_cpu_runtime_document():
    document = copy.deepcopy(_phase_seven_runtime_document())
    record = document["records"][0]
    record["label"] = "Phase 7 CPU HEMS"
    record["accelerator_extra"] = None
    record["machine"]["accelerator"] = {
        "backend": "cpu",
        "name": "Test CPU",
        "index": 0,
    }
    runtime = record["runtime"]
    runtime["accelerator_packages"] = {}
    runtime["jax"]["backend"] = "cpu"
    runtime["jax"]["platform_version"] = "cpu"
    runtime["jax"]["devices"][0]["platform"] = "cpu"
    runtime["jax"]["devices"][0]["kind"] = "Test CPU"
    runtime["accelerator_driver"] = {
        "version": None,
        "source": None,
        "reason": "The cpu backend does not use an NVIDIA GPU driver.",
    }
    runtime["compile_environment"] = {
        "JAX_ENABLE_COMPILATION_CACHE": "false",
        "JAX_PLATFORMS": "cpu",
    }
    record["metrics"]["gpu_memory"] = {
        "status": "unavailable",
        "peak_bytes_in_use": None,
        "peak_bytes_reserved": None,
        "bytes_limit": None,
        "reason": "The cpu backend did not expose allocator statistics.",
    }
    output_path = "benchmarks/architecture/baselines/phase7-cpu-hems.json"
    _attach_run_bundle_evidence(document, output_path)
    _set_canonical_command(document, output_path)
    return document


@pytest.mark.parametrize(
    "baseline_path", BASELINE_PATHS, ids=lambda path: path.stem
)
def test_architecture_baseline_matches_schema(baseline_path: Path):
    schema = json.loads((BENCHMARK_DIR / "baseline.schema.json").read_text())
    baseline = json.loads(baseline_path.read_text())

    validator_class = jsonschema.validators.validator_for(schema)
    validator_class.check_schema(schema)
    validator_class(schema, format_checker=validator_class.FORMAT_CHECKER).validate(
        baseline
    )
    module = runpy.run_path(str(BENCHMARK_SCRIPT))
    module["validate_document"](baseline)


@pytest.mark.parametrize(
    "baseline_path", BASELINE_PATHS, ids=lambda path: path.stem
)
def test_architecture_baseline_has_clean_portable_provenance(baseline_path: Path):
    records = json.loads(baseline_path.read_text())["records"]

    assert len({record["source"]["commit"] for record in records}) == 1
    for record in records:
        assert record["source"]["dirty_worktree"] is False
        assert "uv" in record["command"]
        assert all("/.venv/" not in argument for argument in record["command"])


def test_phase_seven_runtime_schema_requires_complete_provenance():
    document = _phase_seven_runtime_document()
    module = runpy.run_path(str(BENCHMARK_SCRIPT))

    module["validate_document"](document)

    del document["records"][0]["runtime"]["lockfile"]
    with pytest.raises(jsonschema.ValidationError, match="lockfile"):
        module["validate_document"](document)

    document = _phase_seven_runtime_document()
    del document["records"][0]["label"]
    with pytest.raises(jsonschema.ValidationError, match="label"):
        module["validate_document"](document)

    document = _phase_seven_runtime_document()
    document["records"][0]["run_status"] = "interrupted"
    with pytest.raises(jsonschema.ValidationError, match="completed"):
        module["validate_document"](document)


def test_phase_seven_cpu_runtime_has_a_canonical_locked_replay():
    document = _phase_seven_cpu_runtime_document()
    module = runpy.run_path(str(BENCHMARK_SCRIPT))

    module["validate_document"](document)


def test_benchmark_and_run_bundle_capture_the_same_numerical_environment():
    from sageflex.experiments.artifacts import NUMERICAL_RUNTIME_ENV_VARS

    module = runpy.run_path(str(BENCHMARK_SCRIPT))

    assert module["REPRODUCIBILITY_ENV_VARS"] == NUMERICAL_RUNTIME_ENV_VARS
    assert {
        "CUBLAS_WORKSPACE_CONFIG",
        "JAX_DEFAULT_PRNG_IMPL",
        "JAX_RANDOM_SEED_OFFSET",
        "JAX_THREEFRY_GPU_KERNEL_LOWERING",
        "JAX_OPTIMIZATION_LEVEL",
        "JAX_PLATFORM_NAME",
        "NVIDIA_TF32_OVERRIDE",
        "OMP_NUM_THREADS",
    } <= set(NUMERICAL_RUNTIME_ENV_VARS)


def test_reference_environment_rejects_external_and_uncaptured_controls():
    module = runpy.run_path(str(BENCHMARK_SCRIPT))

    with pytest.raises(ValueError, match="external PJRT/dynamic-library"):
        module["_captured_reference_environment"](
            {"PJRT_NAMES_AND_LIBRARY_PATHS": "external-plugin"}
        )
    with pytest.raises(ValueError, match="unrecorded numerical environment"):
        module["_captured_reference_environment"](
            {"JAX_FUTURE_COMPILATION_CONTROL": "1"}
        )


@pytest.mark.parametrize(
    "environment",
    [
        {"LD_AUDIT": "/private/audit.so"},
        {"DYLD_FALLBACK_LIBRARY_PATH": "/private/libraries"},
        {"LD_FUTURE_LOADER_CONTROL": "1"},
    ],
)
def test_reference_environment_rejects_every_dynamic_loader_override(environment):
    module = runpy.run_path(str(BENCHMARK_SCRIPT))

    with pytest.raises(ValueError, match="external PJRT/dynamic-library"):
        module["_captured_reference_environment"](environment)


@pytest.mark.parametrize(
    "name",
    [
        "CUBLAS_FUTURE_NUMERICAL_CONTROL",
        "NVIDIA_FUTURE_NUMERICAL_CONTROL",
        "OMP_FUTURE_NUMERICAL_CONTROL",
    ],
)
def test_reference_environment_rejects_unknown_guarded_controls(name):
    module = runpy.run_path(str(BENCHMARK_SCRIPT))

    with pytest.raises(ValueError, match="unrecorded numerical environment"):
        module["_captured_reference_environment"]({name: "1"})


def test_runtime_provenance_records_name_only_environment_audits():
    from sageflex.experiments.artifacts import numerical_runtime_environment

    audit = numerical_runtime_environment(
        {
            "JAX_DEFAULT_PRNG_IMPL": "threefry2x32",
            "LD_LIBRARY_PATH": "/private/runtime",
            "XLA_FUTURE_CONTROL": "1",
        }
    )

    assert audit["compile_environment"] == {
        "JAX_DEFAULT_PRNG_IMPL": "threefry2x32"
    }
    assert audit["forbidden_environment_variables"] == ["LD_LIBRARY_PATH"]
    assert audit["uncaptured_numerical_environment_variables"] == [
        "XLA_FUTURE_CONTROL"
    ]


def test_project_lock_records_accelerator_runtime_versions():
    from sageflex.experiments.provenance import lockfile_record

    lockfile = lockfile_record(REPOSITORY_ROOT)

    assert lockfile["path"] == "uv.lock"
    assert {
        "jax-cuda12-pjrt",
        "jax-cuda12-plugin",
        "libtpu",
    } <= set(lockfile["locked_numerical_versions"])


def test_phase_seven_runtime_semantics_reject_inconsistent_hardware():
    document = _phase_seven_runtime_document()
    document["records"][0]["runtime"]["jax"]["devices"][0][
        "kind"
    ] = "Different GPU"
    _sync_runtime_evidence(document)
    module = runpy.run_path(str(BENCHMARK_SCRIPT))

    with pytest.raises(ValueError, match="device names disagree"):
        module["validate_document"](document)

    document = _phase_seven_runtime_document()
    document["records"][0]["runtime"]["accelerator_driver"] = {
        "version": None,
        "source": None,
        "reason": "driver query failed",
    }
    _sync_runtime_evidence(document)
    with pytest.raises(ValueError, match="requires the GPU driver version"):
        module["validate_document"](document)


def test_phase_seven_runtime_semantics_require_explicit_lock_deviations():
    document = _phase_seven_runtime_document()
    document["records"][0]["runtime"]["packages"]["jax"] = "0.9.3"
    _sync_runtime_evidence(document)
    module = runpy.run_path(str(BENCHMARK_SCRIPT))

    with pytest.raises(ValueError, match="unrecorded lock deviation"):
        module["validate_document"](document)


def test_historical_schema_does_not_accept_phase_seven_only_fields():
    document = json.loads(
        (BASELINE_DIR / "2026-07-31-current.json").read_text(encoding="utf-8")
    )
    document["records"][0]["accelerator_extra"] = None
    module = runpy.run_path(str(BENCHMARK_SCRIPT))

    with pytest.raises(jsonschema.ValidationError):
        module["validate_document"](document)


@pytest.mark.parametrize("label", [" ", "x" * 121])
def test_historical_schema_preserves_its_original_label_contract(label):
    document = json.loads(
        (BASELINE_DIR / "2026-07-31-current.json").read_text(encoding="utf-8")
    )
    document["records"][0]["label"] = label
    module = runpy.run_path(str(BENCHMARK_SCRIPT))

    module["validate_document"](document)

    document = json.loads(
        (BASELINE_DIR / "2026-07-31-current.json").read_text(encoding="utf-8")
    )
    document["records"][1]["metrics"]["profile_cache_hit"] = False
    with pytest.raises(jsonschema.ValidationError):
        module["validate_document"](document)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda metrics: metrics.__setitem__(
                "environment_steps_per_second", float("nan")
            ),
            "metrics disagree with embedded evidence",
        ),
        (
            lambda metrics: metrics.__setitem__(
                "environment_steps_per_second", 1.0
            ),
            "metrics disagree with embedded evidence",
        ),
        (
            lambda metrics: metrics.__setitem__("environment_steps", 1),
            "metrics disagree with embedded evidence",
        ),
        (
            lambda metrics: metrics.__setitem__("wall_seconds", 1.0),
            "metrics disagree with embedded evidence",
        ),
    ],
)
def test_phase_seven_runtime_rejects_inconsistent_metrics(mutate, message):
    document = _phase_seven_runtime_document()
    mutate(document["records"][0]["metrics"])
    module = runpy.run_path(str(BENCHMARK_SCRIPT))

    with pytest.raises(ValueError, match=message):
        module["validate_document"](document)


def test_phase_seven_runtime_rejects_unhashed_evidence_changes():
    document = _phase_seven_runtime_document()
    document["records"][0]["run_bundle_evidence"]["metadata"]["details"][
        "sample_count"
    ] = 1
    module = runpy.run_path(str(BENCHMARK_SCRIPT))

    with pytest.raises(ValueError, match="evidence SHA-256 is inconsistent"):
        module["validate_document"](document)


def test_phase_seven_runtime_recomputes_workload_from_evidence():
    document = _phase_seven_runtime_document()
    document["records"][0]["run_bundle_evidence"]["metadata"]["details"][
        "sample_count"
    ] = 1
    _sync_metrics_from_evidence(document)
    module = runpy.run_path(str(BENCHMARK_SCRIPT))

    with pytest.raises(ValueError, match="total environment steps are inconsistent"):
        module["validate_document"](document)


def test_phase_seven_runtime_binds_external_timing_measurement():
    document = _phase_seven_runtime_document()
    document["records"][0]["run_bundle_evidence"]["measurement"][
        "wall_seconds"
    ] = 1.0
    _sync_metrics_from_evidence(document)
    module = runpy.run_path(str(BENCHMARK_SCRIPT))

    with pytest.raises(ValueError, match="wall time cannot be shorter"):
        module["validate_document"](document)


def test_phase_seven_runtime_rejects_rehashed_identity_tampering():
    document = _phase_seven_runtime_document()
    document["records"][0]["run_bundle_evidence"]["metadata"]["environment"][
        "layout"
    ]["num_agents"] = 4
    _rehash_evidence(document)
    module = runpy.run_path(str(BENCHMARK_SCRIPT))

    with pytest.raises(ValueError, match="compatibility mismatch"):
        module["validate_document"](document)


def test_phase_seven_runtime_rejects_missing_dataset_evidence():
    document = _phase_seven_runtime_document()
    del document["records"][0]["run_bundle_evidence"]["dataset_files"][-1]
    _rehash_evidence(document)
    module = runpy.run_path(str(BENCHMARK_SCRIPT))

    with pytest.raises(ValueError, match="manifest then configured groups"):
        module["validate_document"](document)


def test_phase_seven_evidence_omits_host_identity_and_absolute_dataset_paths():
    document = _phase_seven_runtime_document()
    record = document["records"][0]
    evidence = record["run_bundle_evidence"]
    local_path = evidence["dataset"]["dataset"]["local_path"]

    assert "hostname" not in record["machine"]
    assert "hostname" not in evidence["measurement"]["machine"]
    assert not Path(local_path).is_absolute()
    assert str(REPOSITORY_ROOT) not in json.dumps(evidence)


def test_phase_seven_runtime_rejects_absolute_embedded_dataset_path():
    document = _phase_seven_runtime_document()
    document["records"][0]["run_bundle_evidence"]["dataset"]["dataset"][
        "local_path"
    ] = "/home/private/example_device_data"
    _rehash_evidence(document)
    module = runpy.run_path(str(BENCHMARK_SCRIPT))

    with pytest.raises(ValueError, match="normalized repository-relative"):
        module["validate_document"](document)


def test_phase_seven_schema_rejects_hostname_in_new_machine_records():
    document = _phase_seven_runtime_document()
    document["records"][0]["machine"]["hostname"] = "private-host"
    module = runpy.run_path(str(BENCHMARK_SCRIPT))

    with pytest.raises(jsonschema.ValidationError, match="hostname"):
        module["validate_document"](document)


def test_phase_seven_runtime_requires_canonical_accelerator_replay():
    document = _phase_seven_runtime_document()
    command = document["records"][0]["command"]
    del command[command.index("--extra") : command.index("--extra") + 2]
    module = runpy.run_path(str(BENCHMARK_SCRIPT))

    with pytest.raises(ValueError, match="not canonical"):
        module["validate_document"](document)


def test_phase_seven_replay_unsets_every_absent_numerical_variable():
    document = _phase_seven_runtime_document()
    record = document["records"][0]
    command = record["command"]
    environment = record["runtime"]["compile_environment"]
    module = runpy.run_path(str(BENCHMARK_SCRIPT))

    for name in module["REPRODUCIBILITY_ENV_VARS"]:
        if name in environment:
            assert f"{name}={environment[name]}" in command
            continue
        assert any(
            command[index : index + 2] == ["-u", name]
            for index in range(len(command) - 1)
        )
    for name in module["REFERENCE_FORBIDDEN_RUNTIME_ENV_VARS"]:
        assert any(
            command[index : index + 2] == ["-u", name]
            for index in range(len(command) - 1)
        )
    assert command[command.index("--profile-cache-state") + 1] == "cold"


@pytest.mark.parametrize(
    ("field", "value"),
    [("id", 1), ("process_index", 1)],
)
def test_phase_seven_runtime_rejects_nonlocal_device_identity(field, value):
    document = _phase_seven_runtime_document()
    document["records"][0]["runtime"]["jax"]["devices"][0][field] = value
    _sync_runtime_evidence(document)
    module = runpy.run_path(str(BENCHMARK_SCRIPT))

    with pytest.raises(ValueError, match="id=0 and process_index=0"):
        module["validate_document"](document)


@pytest.mark.parametrize(
    "audit_field",
    [
        "forbidden_environment_variables",
        "uncaptured_numerical_environment_variables",
    ],
)
def test_phase_seven_runtime_requires_empty_environment_audits(audit_field):
    document = _phase_seven_runtime_document()
    document["records"][0]["runtime"][audit_field] = ["JAX_UNRECORDED"]
    _sync_runtime_evidence(document)
    module = runpy.run_path(str(BENCHMARK_SCRIPT))

    with pytest.raises(ValueError, match="external PJRT|uncaptured numerical"):
        module["validate_document"](document)


def test_phase_seven_runtime_rejects_persistent_compilation_cache():
    document = _phase_seven_runtime_document()
    environment = document["records"][0]["runtime"]["compile_environment"]
    environment["JAX_COMPILATION_CACHE_DIR"] = "/tmp/shared-cache"
    command = document["records"][0]["command"]
    command.insert(2, "JAX_COMPILATION_CACHE_DIR=/tmp/shared-cache")
    _sync_runtime_evidence(document)
    module = runpy.run_path(str(BENCHMARK_SCRIPT))

    with pytest.raises(ValueError, match="persistent compilation cache"):
        module["validate_document"](document)


def test_phase_seven_runtime_rejects_eager_jax_debug_environment():
    document = _phase_seven_runtime_document()
    environment = document["records"][0]["runtime"]["compile_environment"]
    environment["JAX_DISABLE_JIT"] = "true"
    command = document["records"][0]["command"]
    command.insert(3, "JAX_DISABLE_JIT=true")
    _sync_runtime_evidence(document)
    module = runpy.run_path(str(BENCHMARK_SCRIPT))

    with pytest.raises(ValueError, match="debug/eager flags"):
        module["validate_document"](document)


@pytest.mark.parametrize(
    ("environment_key", "message"),
    [
        ("JAX_ENABLE_COMPILATION_CACHE", "JAX_ENABLE_COMPILATION_CACHE=false"),
        ("CUDA_CACHE_DISABLE", "CUDA_CACHE_DISABLE=1"),
    ],
)
def test_phase_seven_runtime_requires_disabled_compilation_caches(
    environment_key, message
):
    document = _phase_seven_runtime_document()
    environment = document["records"][0]["runtime"]["compile_environment"]
    del environment[environment_key]
    _sync_runtime_evidence(document)
    module = runpy.run_path(str(BENCHMARK_SCRIPT))

    with pytest.raises(ValueError, match=message):
        module["validate_document"](document)


def test_phase_seven_runtime_rejects_impossible_device_reservation():
    document = _phase_seven_runtime_document()
    memory = document["records"][0]["run_bundle_evidence"]["measurement"][
        "gpu_memory"
    ]
    memory["peak_bytes_reserved"] = memory["bytes_limit"] + 1
    _sync_metrics_from_evidence(document)
    module = runpy.run_path(str(BENCHMARK_SCRIPT))

    with pytest.raises(ValueError, match="reservation exceeds"):
        module["validate_document"](document)


def test_phase_seven_runtime_requires_an_isolated_cold_profile_cache():
    document = _phase_seven_runtime_document()
    document["records"][0]["run_bundle_evidence"]["metadata"]["details"][
        "profile_cache_hit"
    ] = True
    _sync_metrics_from_evidence(document)
    module = runpy.run_path(str(BENCHMARK_SCRIPT))

    with pytest.raises(ValueError, match="cold cache"):
        module["validate_document"](document)


def test_cold_profile_cache_does_not_touch_the_user_cache(tmp_path, monkeypatch):
    user_cache = tmp_path / "user-cache"
    user_cache.mkdir()
    sentinel = user_cache / "keep.txt"
    sentinel.write_text("user data", encoding="utf-8")
    monkeypatch.setenv("XDG_CACHE_HOME", str(user_cache))
    module = runpy.run_path(str(BENCHMARK_SCRIPT))

    with module["_isolated_profile_cache"]("cold"):
        isolated_cache = Path(os.environ["XDG_CACHE_HOME"])
        assert isolated_cache != user_cache
        assert not any(isolated_cache.iterdir())
        (isolated_cache / "benchmark.txt").write_text("temporary", encoding="utf-8")

    assert os.environ["XDG_CACHE_HOME"] == str(user_cache)
    assert sentinel.read_text(encoding="utf-8") == "user data"
    assert not isolated_cache.exists()


def test_reference_config_requires_tracked_bytes_and_disabled_tracking(
    tmp_path, monkeypatch
):
    config_path = tmp_path / "config.py"
    config_bytes = b"config = {'tracking_mode': 'disabled'}\n"
    config_path.write_bytes(config_bytes)
    import sageflex

    monkeypatch.setattr(
        sageflex,
        "load_config",
        lambda path: SimpleNamespace(tracking_mode="online"),
    )
    module = runpy.run_path(str(BENCHMARK_SCRIPT))

    with pytest.raises(ValueError, match="tracking_mode='disabled'"):
        module["_load_reference_config"](config_path, config_bytes)
    with pytest.raises(ValueError, match="bytes differ"):
        module["_load_reference_config"](config_path, b"different")


def test_runtime_benchmark_trains_the_prevalidated_config_object(
    tmp_path, monkeypatch
):
    from sageflex.experiments import training

    class TrainingReached(RuntimeError):
        pass

    config = SimpleNamespace(tracking_mode="disabled")
    config_path = tmp_path / "config.py"
    calls = []

    def train_prevalidated(received_config, *, config_path):
        calls.append((received_config, config_path))
        raise TrainingReached

    monkeypatch.setattr(
        training,
        "_run_training_with_verified_config",
        train_prevalidated,
    )
    module = runpy.run_path(str(BENCHMARK_SCRIPT))
    benchmark = module["_run_training_benchmark"]
    benchmark.__globals__["_jax_device_metrics"] = lambda: (
        {"backend": "cpu", "name": "Test CPU", "index": 0},
        {},
    )
    args = SimpleNamespace(accelerator="cpu", config=config_path)

    with pytest.raises(TrainingReached):
        benchmark(
            args,
            config=config,
            config_relative=Path("conf/config.py"),
            output_relative=Path("benchmarks/architecture/baselines/test.json"),
            environment={},
            source_metadata={"commit": "a" * 40, "dirty_worktree": False},
            tracked_config=b"config = {}\n",
            expected_dataset_digest="b" * 64,
            dataset_files=[],
            expected_dataset_root=tmp_path,
            expected_dataset_id="dataset",
        )

    assert calls == [(config, config_path.resolve())]


def _write_repository_profile_dataset(repository: Path) -> Path:
    dataset_root = repository / "src" / "sageflex" / "data" / "dataset"
    dataset_root.mkdir(parents=True)
    for relative_path, payload in _dataset_payloads().items():
        target = dataset_root / Path(relative_path).name
        target.write_bytes(payload)
    return dataset_root


def test_repository_dataset_evidence_recomputes_tracked_source_digest(tmp_path):
    repository = tmp_path / "repository"
    config_path = repository / "conf" / "benchmark.py"
    config_path.parent.mkdir(parents=True)
    config_path.write_text("config = {}\n", encoding="utf-8")
    dataset_root = _write_repository_profile_dataset(repository)
    config = SimpleNamespace(
        profile_data={
            "path": "../src/sageflex/data/dataset",
            "shared": {
                "agent": True,
                "demand": True,
                "heat_pump": True,
                "solar": True,
            },
        }
    )
    module = runpy.run_path(str(BENCHMARK_SCRIPT))
    repository_evidence = module["_repository_dataset_evidence"]
    repository_evidence.__globals__["REPOSITORY_ROOT"] = repository
    repository_evidence.__globals__["_tracked_dataset_file_at_commit"] = (
        lambda relative_path, commit: (repository / relative_path).read_bytes()
    )

    digest, files, resolved_root, dataset_id = repository_evidence(
        config,
        config_path=config_path,
        commit="a" * 40,
    )

    payloads = [
        (item["label"], (repository / item["path"]).read_bytes())
        for item in files
    ]
    assert digest == module["_portable_dataset_digest"](payloads)
    assert resolved_root == dataset_root
    assert dataset_id == "example-device-data"


def test_repository_dataset_evidence_rejects_external_and_changed_sources(
    tmp_path,
):
    repository = tmp_path / "repository"
    config_path = repository / "conf" / "benchmark.py"
    config_path.parent.mkdir(parents=True)
    config_path.write_text("config = {}\n", encoding="utf-8")
    dataset_root = _write_repository_profile_dataset(repository)
    shared = {
        "agent": True,
        "demand": True,
        "heat_pump": True,
        "solar": True,
    }
    module = runpy.run_path(str(BENCHMARK_SCRIPT))
    repository_evidence = module["_repository_dataset_evidence"]
    repository_evidence.__globals__["REPOSITORY_ROOT"] = repository

    external = SimpleNamespace(
        profile_data={
            "path": "../../outside/src/sageflex/data/dataset",
            "shared": shared,
        }
    )
    with pytest.raises(ValueError, match="repository-backed"):
        repository_evidence(
            external,
            config_path=config_path,
            commit="a" * 40,
        )

    config = SimpleNamespace(
        profile_data={
            "path": "../src/sageflex/data/dataset",
            "shared": shared,
        }
    )
    repository_evidence.__globals__["_tracked_dataset_file_at_commit"] = (
        lambda relative_path, commit: (
            b"changed"
            if relative_path.name == "demand.csv"
            else (repository / relative_path).read_bytes()
        )
    )
    with pytest.raises(ValueError, match="differs from the selected source commit"):
        repository_evidence(
            config,
            config_path=config_path,
            commit="a" * 40,
        )


def test_repository_dataset_rejects_git_symlinks(monkeypatch):
    module = runpy.run_path(str(BENCHMARK_SCRIPT))
    tracked = module["_tracked_dataset_file_at_commit"]
    monkeypatch.setattr(
        tracked.__globals__["subprocess"],
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0,
            stdout="120000 blob deadbeef\tdataset.csv\n",
        ),
    )

    with pytest.raises(ValueError, match="regular Git files"):
        tracked(Path("dataset.csv"), "a" * 40)


def test_phase_seven_runtime_requires_one_visible_device():
    document = _phase_seven_runtime_document()
    device = dict(document["records"][0]["runtime"]["jax"]["devices"][0])
    device["id"] = 1
    document["records"][0]["runtime"]["jax"]["devices"].append(device)
    _sync_runtime_evidence(document)
    module = runpy.run_path(str(BENCHMARK_SCRIPT))

    with pytest.raises(ValueError, match="exactly one JAX device"):
        module["validate_document"](document)


def test_benchmark_docs_preserve_the_recorded_replay_command(monkeypatch):
    monkeypatch.syspath_prepend(str(BENCHMARK_DIR))
    module = runpy.run_path(str(RENDER_SCRIPT))
    document = _phase_seven_runtime_document()
    record = document["records"][0]

    markdown = module["render_markdown"](
        [(BASELINE_DIR / "phase7-gpu-hems.json", record)]
    )

    assert shlex.join(record["command"]) in markdown
    assert record["source"]["commit"] in markdown
    assert "JAX 0.9.2" in markdown
    assert "100,000,000 B" in markdown
    assert "updates=500; B=500; T=96; steps=24,000,000" in markdown
    assert "profile cache=cold; storage=memory" in markdown
    assert "CPU x86_64" in markdown
    assert "after the first Grain batch has been fetched" in markdown
    assert "not a digital signature or third-party attestation" in markdown


def test_benchmark_docs_render_values_from_evidence(monkeypatch):
    monkeypatch.syspath_prepend(str(BENCHMARK_DIR))
    module = runpy.run_path(str(RENDER_SCRIPT))
    document = _phase_seven_runtime_document()
    record = document["records"][0]
    record["metrics"]["jit_seconds"] = 999.0
    record["runtime"]["packages"]["jax"] = "forged"
    record["machine"]["cpu"] = "forged"
    record["source"]["commit"] = "f" * 40

    markdown = module["render_markdown"](
        [(BASELINE_DIR / "phase7-gpu-hems.json", record)]
    )

    assert "10.000000" in markdown
    assert "JAX 0.9.2" in markdown
    assert "CPU x86_64" in markdown
    assert "a" * 40 in markdown
    assert "forged" not in markdown


def test_benchmark_docs_recompute_the_repository_dataset(monkeypatch):
    monkeypatch.syspath_prepend(str(BENCHMARK_DIR))
    module = runpy.run_path(str(RENDER_SCRIPT))
    record = _phase_seven_runtime_document()["records"][0]
    payloads = _dataset_payloads()
    module["_verify_repository_dataset"].__globals__["_git_file_at_commit"] = (
        lambda commit, path: payloads[path]
    )

    module["_verify_repository_dataset"](record, "a" * 40)

    dataset = record["run_bundle_evidence"]["dataset"]["dataset"]
    dataset["local_path"] = "/home/private/example_device_data"
    with pytest.raises(ValueError, match="local_path"):
        module["_verify_repository_dataset"](record, "a" * 40)
    dataset["local_path"] = "src/sageflex/data/envs/example_device_data"

    payloads["src/sageflex/data/envs/example_device_data/demand.csv"] = b"changed"
    with pytest.raises(ValueError, match="size disagrees|hash disagrees"):
        module["_verify_repository_dataset"](record, "a" * 40)


def test_benchmark_docs_bind_dataset_paths_to_the_tracked_manifest(monkeypatch):
    monkeypatch.syspath_prepend(str(BENCHMARK_DIR))
    module = runpy.run_path(str(RENDER_SCRIPT))
    record = _phase_seven_runtime_document()["records"][0]
    evidence = record["run_bundle_evidence"]
    payloads = _dataset_payloads()
    manifest_path = "src/sageflex/data/envs/example_device_data/manifest.json"
    manifest = json.loads(payloads[manifest_path])
    manifest["groups"]["demand"]["file"] = "different.csv"
    payloads[manifest_path] = json.dumps(manifest, sort_keys=True).encode()
    manifest_record = evidence["dataset_files"][0]
    manifest_record["size"] = len(payloads[manifest_path])
    manifest_record["sha256"] = hashlib.sha256(payloads[manifest_path]).hexdigest()
    module["_verify_repository_dataset"].__globals__["_git_file_at_commit"] = (
        lambda commit, path: payloads[path]
    )

    with pytest.raises(ValueError, match="path disagrees with manifest"):
        module["_verify_repository_dataset"](record, "a" * 40)


def test_benchmark_docs_loader_validates_recorded_source(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(BENCHMARK_DIR))
    module = runpy.run_path(str(RENDER_SCRIPT))
    load_records = module["_load_runtime_records"]
    load_records.__globals__["REPOSITORY_ROOT"] = tmp_path
    baseline_dir = tmp_path / "benchmarks" / "architecture" / "baselines"
    baseline_dir.mkdir(parents=True)
    paths = [
        baseline_dir / "phase7-cpu-hems.json",
        baseline_dir / "phase7-gpu-hems.json",
    ]
    documents = [
        _phase_seven_cpu_runtime_document(),
        _phase_seven_runtime_document(),
    ]
    lock_payload = b"locked environment"
    config_payload = b"config = {}\n"
    repository_payloads = {
        "uv.lock": lock_payload,
        "conf/ippo_hems.py": config_payload,
        **_dataset_payloads(),
    }
    load_records.__globals__["_git_file_at_commit"] = (
        lambda commit, path: repository_payloads[path]
    )
    for document, path in zip(documents, paths, strict=True):
        record = document["records"][0]
        record["runtime"]["lockfile"]["sha256"] = hashlib.sha256(
            lock_payload
        ).hexdigest()
        record["config_sha256"] = hashlib.sha256(config_payload).hexdigest()
        output_path = path.relative_to(tmp_path).as_posix()
        _attach_run_bundle_evidence(document, output_path)
        _set_canonical_command(document, output_path)
        path.write_text(json.dumps(document), encoding="utf-8")

    records = load_records(paths)
    assert [record["accelerator_extra"] for _, record in records] == [None, "cuda12"]

    gpu_document = documents[1]
    gpu_record = gpu_document["records"][0]
    gpu_record["source"]["dirty_worktree"] = True
    output_path = paths[1].relative_to(tmp_path).as_posix()
    _attach_run_bundle_evidence(gpu_document, output_path)
    _set_canonical_command(gpu_document, output_path)
    paths[1].write_text(json.dumps(gpu_document), encoding="utf-8")
    with pytest.raises(ValueError, match="clean source|dirty evidence"):
        load_records(paths)

    gpu_record["source"]["dirty_worktree"] = False
    gpu_record["runtime"]["lockfile"]["sha256"] = "f" * 64
    _attach_run_bundle_evidence(gpu_document, output_path)
    _set_canonical_command(gpu_document, output_path)
    paths[1].write_text(json.dumps(gpu_document), encoding="utf-8")
    with pytest.raises(ValueError, match="lock hash does not match"):
        load_records(paths)

    gpu_record["runtime"]["lockfile"]["sha256"] = hashlib.sha256(
        lock_payload
    ).hexdigest()
    gpu_record["config_sha256"] = "f" * 64
    _attach_run_bundle_evidence(gpu_document, output_path)
    _set_canonical_command(gpu_document, output_path)
    paths[1].write_text(json.dumps(gpu_document), encoding="utf-8")
    with pytest.raises(ValueError, match="config hash does not match"):
        load_records(paths)


def test_benchmark_docs_loader_rejects_external_evidence(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(BENCHMARK_DIR))
    module = runpy.run_path(str(RENDER_SCRIPT))
    load_records = module["_load_runtime_records"]
    load_records.__globals__["REPOSITORY_ROOT"] = tmp_path / "repository"
    evidence = tmp_path / "external.json"
    evidence.write_text(json.dumps(_phase_seven_runtime_document()), encoding="utf-8")

    with pytest.raises(ValueError, match="must be inside the repository"):
        load_records([evidence])


def test_benchmark_docs_require_one_cpu_and_one_cuda_record(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(BENCHMARK_DIR))
    module = runpy.run_path(str(RENDER_SCRIPT))
    load_records = module["_load_runtime_records"]
    load_records.__globals__["REPOSITORY_ROOT"] = tmp_path
    load_records.__globals__["_verify_recorded_source"] = lambda path, record: None
    evidence = tmp_path / "benchmarks" / "architecture" / "baselines" / "gpu.json"
    evidence.parent.mkdir(parents=True)
    document = _phase_seven_runtime_document()
    output_path = evidence.relative_to(tmp_path).as_posix()
    _attach_run_bundle_evidence(document, output_path)
    _set_canonical_command(document, output_path)
    evidence.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ValueError, match="exactly one CPU and one CUDA"):
        load_records([evidence])


def test_benchmark_docs_reject_external_output(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(BENCHMARK_DIR))
    module = runpy.run_path(str(RENDER_SCRIPT))

    with pytest.raises(ValueError, match="output must be docs/benchmarks.md"):
        module["_repository_output"](tmp_path / "benchmarks.md")


def test_benchmark_docs_loader_rejects_mixed_commits(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(BENCHMARK_DIR))
    module = runpy.run_path(str(RENDER_SCRIPT))
    load_records = module["_load_runtime_records"]
    load_records.__globals__["REPOSITORY_ROOT"] = tmp_path
    lock_payload = b"locked environment"
    config_payload = b"config = {}\n"
    repository_payloads = {
        "uv.lock": lock_payload,
        "conf/ippo_hems.py": config_payload,
        **_dataset_payloads(),
    }
    load_records.__globals__["_git_file_at_commit"] = (
        lambda commit, path: repository_payloads[path]
    )
    baseline_dir = tmp_path / "benchmarks" / "architecture" / "baselines"
    baseline_dir.mkdir(parents=True)
    paths = [baseline_dir / "cpu.json", baseline_dir / "gpu.json"]

    for index, path in enumerate(paths):
        document = _phase_seven_runtime_document()
        record = document["records"][0]
        record["source"]["commit"] = ("a" if index == 0 else "b") * 40
        record["runtime"]["lockfile"]["sha256"] = hashlib.sha256(
            lock_payload
        ).hexdigest()
        record["config_sha256"] = hashlib.sha256(config_payload).hexdigest()
        output_path = path.relative_to(tmp_path).as_posix()
        _attach_run_bundle_evidence(document, output_path)
        _set_canonical_command(document, output_path)
        path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ValueError, match="cannot mix source commits"):
        load_records(paths)


def test_phase_one_public_import_meets_the_reference_budget():
    baseline = json.loads(
        (BASELINE_DIR / "2026-07-31-phase1-import.json").read_text()
    )
    metrics = baseline["records"][0]["metrics"]

    assert metrics["import_seconds"] < 0.5
    assert metrics["peak_rss_kib"] < 80 * 1024


def test_phase_three_gpu_runtime_meets_the_five_percent_gate():
    phase_zero = json.loads(
        (BASELINE_DIR / "2026-07-31-current.json").read_text()
    )["records"][1]["metrics"]
    phase_two = json.loads(
        (BASELINE_DIR / "2026-07-31-phase2-runtime.json").read_text()
    )["records"][1]["metrics"]
    phase_three_records = json.loads(
        (BASELINE_DIR / "2026-08-01-phase3-runtime.json").read_text()
    )["records"]
    phase_three = next(
        record["metrics"]
        for record in phase_three_records
        if record["machine"]["accelerator"]["backend"] == "gpu"
    )

    assert phase_three["logical_agents"] == 3
    assert phase_three["episodes_per_batch"] == 500
    assert phase_three["episode_steps_per_update"] == 96
    assert phase_three["jit_seconds"] <= phase_zero["jit_seconds"] * 1.05
    assert (
        phase_three["steady_state_seconds"]
        <= phase_zero["steady_state_seconds"] * 1.05
    )
    assert (
        phase_three["environment_steps_per_second"]
        >= phase_zero["environment_steps_per_second"] * 0.95
    )
    assert phase_three["peak_rss_kib"] <= phase_zero["peak_rss_kib"] * 1.05
    assert (
        phase_three["gpu_memory"]["peak_bytes_in_use"]
        <= phase_zero["gpu_memory"]["peak_bytes_in_use"] * 1.05
    )
    assert phase_three["host_compact_bytes"] == 15_360
    assert phase_three["accelerator_batch_bytes"] == 960_000
    assert phase_three["jit_seconds"] <= phase_two["jit_seconds"] * 1.05
    assert (
        phase_three["steady_state_seconds"]
        <= phase_two["steady_state_seconds"] * 1.05
    )
    assert (
        phase_three["environment_steps_per_second"]
        >= phase_two["environment_steps_per_second"] * 0.95
    )
    assert phase_three["peak_rss_kib"] <= phase_two["peak_rss_kib"] * 1.05
    assert (
        phase_three["gpu_memory"]["peak_bytes_in_use"]
        <= phase_two["gpu_memory"]["peak_bytes_in_use"] * 1.05
    )


def test_phase_zero_shape_signatures_cover_hems_and_network_cases():
    signatures = json.loads(
        (BENCHMARK_DIR / "contracts" / "phase0_shape_signatures.json").read_text()
    )

    assert signatures["schema_version"] == "sageflex-phase0-shapes-0.1"
    assert set(signatures["cases"]) == {"two_node_hems", "two_node_distnet"}
    for case in signatures["cases"].values():
        assert (case["A"], case["D"], case["C"]) == (2, 2, 2)
        assert case["step"]["info_sections"] == [
            "margins",
            "normalised",
            "original",
        ]
        for observation in case["reset_observations"].values():
            assert observation == {"dtype": "float32", "shape": [8]}


def test_phase_two_shape_signatures_preserve_the_typed_transition_contract():
    signatures = json.loads(
        (BENCHMARK_DIR / "contracts" / "phase2_shape_signatures.json").read_text()
    )

    assert signatures["schema_version"] == "sageflex-phase2-shapes-0.2"
    for case in signatures["cases"].values():
        assert case["state"]["scalar_int_fields"] == ["t"]
        assert case["state"]["scalar_int_dtype"] == "int32"
        assert case["step"] == {
            "reward": {"dtype": "float32", "shape_by_agent": []},
            "global_observation": {"dtype": "float32", "shape": [16]},
            "flags": {"dtype": "bool", "shape": []},
            "discount": {"dtype": "float32", "shape": []},
            "agent_cost": {"dtype": "float32", "shape": [2]},
        }


@pytest.mark.parametrize(
    "arguments",
    [["--help"], ["import", "--help"], ["runtime", "--help"]],
)
def test_benchmark_cli_help(arguments):
    result = subprocess.run(
        [sys.executable, str(BENCHMARK_SCRIPT), *arguments],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "usage:" in result.stdout


def test_runtime_benchmark_rejects_an_ambiguous_label_before_training():
    module = runpy.run_path(str(BENCHMARK_SCRIPT))

    with pytest.raises(SystemExit):
        module["_build_parser"]().parse_args(
            [
                "runtime",
                "--accelerator",
                "cpu",
                "--profile-cache-state",
                "cold",
                "--label",
                " padded ",
                "--output",
                "benchmarks/architecture/baselines/test.json",
                "conf/ippo_hems.py",
            ]
        )


@pytest.mark.parametrize(
    "label",
    ["GPU\n| forged row", "<script>", "**bold**", "heading # forged"],
)
def test_runtime_benchmark_rejects_structural_labels_before_training(label):
    module = runpy.run_path(str(BENCHMARK_SCRIPT))

    with pytest.raises(SystemExit):
        module["_build_parser"]().parse_args(
            [
                "runtime",
                "--accelerator",
                "cpu",
                "--profile-cache-state",
                "cold",
                "--label",
                label,
                "--output",
                "benchmarks/architecture/baselines/test.json",
                "conf/ippo_hems.py",
            ]
        )


def test_benchmark_docs_cli_help():
    result = subprocess.run(
        [sys.executable, str(RENDER_SCRIPT), "--help"],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "usage:" in result.stdout


def test_benchmark_docs_match_strict_phase_seven_evidence_when_present(
    monkeypatch,
):
    phase_seven_paths = [
        path
        for path in BASELINE_PATHS
        if json.loads(path.read_text(encoding="utf-8"))["schema_version"]
        == "sageflex-architecture-baseline-0.2"
    ]
    documentation = (REPOSITORY_ROOT / "docs" / "benchmarks.md").read_text(
        encoding="utf-8"
    )
    if not phase_seven_paths:
        assert "No Phase 7 measurement is shown yet." in documentation
        return

    monkeypatch.syspath_prepend(str(BENCHMARK_DIR))
    module = runpy.run_path(str(RENDER_SCRIPT))
    records = module["_load_runtime_records"](phase_seven_paths)
    assert documentation == module["render_markdown"](records)


def test_runtime_bundle_path_is_parsed_from_runner_output():
    module = runpy.run_path(str(BENCHMARK_SCRIPT))
    output = "Run bundle: /tmp/sageflex-run\n"

    required_match = module["_required_match"]
    match = required_match(
        module["RUN_BUNDLE_PATTERN"],
        "run bundle path",
        output,
    )
    assert match.group(1) == "/tmp/sageflex-run"
    with pytest.raises(RuntimeError, match="missing metric"):
        required_match(
            module["RUN_BUNDLE_PATTERN"],
            "missing metric",
            "",
        )
