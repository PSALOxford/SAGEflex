"""Strict tests for the versioned Phase 5 artifact boundary."""

from dataclasses import dataclass, replace
import hashlib
import importlib
import json
import gzip
import shutil
from pathlib import Path
import sys
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from sageflex.algorithms.api import PolicyArtifact
from sageflex.algorithm_tools import artifacts, provenance
from sageflex.data.scenario import EpisodeScheduleSnapshot

from sageflex.algorithm_tools.artifacts import (
    CheckpointRecord,
    DatasetProvenance,
    MetricRecord,
    NormalizationProvenance,
    RunBundle,
    RunnerCounters,
    SeedRecord,
    SourceProvenance,
    append_metric,
    array_document,
    build_run_identity,
    canonical_json,
    environment_metadata_document,
    fingerprint_json,
    load_checkpoint,
    load_policy_artifact,
    read_metrics,
    save_checkpoint,
    save_policy_artifact,
    truncate_metrics,
    write_json_document,
)
from sageflex.algorithm_tools.provenance import (
    capture_callable_provenance,
    capture_source_provenance,
    collect_runtime_callables,
    resolved_config_document,
)
from sageflex.algorithm_tools.configuration import _load_config_source, load_config


class _RuntimeCustomBlock:
    pass


def test_config_array_identity_preserves_values_dtype_shape_and_weak_type():
    config = load_config("tests/configs/hems/ippo_smoke_2node.py")

    def describe(parameters):
        return resolved_config_document(replace(config, environment_options=parameters))

    parameters = {
        "meter_efficiency": np.asarray([0.8, 0.9], dtype=np.float32),
        "impedance": np.asarray([[1.0 + 2.0j]], dtype=np.complex64),
        "empty_connections": np.empty((0, 3), dtype=np.int32),
    }
    host = describe(parameters)
    device = describe({name: jnp.asarray(array) for name, array in parameters.items()})
    assert canonical_json(host) == canonical_json(device)
    encoded = host["environment_options"]
    assert encoded["impedance"] == {
        "array": {
            "dtype": "complex64",
            "shape": [1, 1],
            "real": [[1.0]],
            "imag": [[2.0]],
        }
    }
    assert encoded["empty_connections"] == {
        "array": {"dtype": "int32", "shape": [0, 3], "values": []}
    }
    for changed in (
        {"meter_efficiency": np.asarray([0.7, 0.9], dtype=np.float32)},
        {"meter_efficiency": parameters["meter_efficiency"].astype(np.float64)},
        {"empty_connections": np.empty((0, 2), dtype=np.int32)},
    ):
        assert fingerprint_json(describe(parameters | changed)) != fingerprint_json(
            host
        )
    assert describe({"gain": jnp.asarray(1.0)}) != describe(
        {"gain": jnp.asarray(1.0, dtype=jnp.float32)}
    )


def test_config_arrays_keep_the_existing_nonfinite_parameter_rejection():
    config = load_config("tests/configs/hems/ippo_smoke_2node.py")
    for array in (np.asarray([np.nan]), jnp.asarray([1j * np.inf])):
        with pytest.raises(
            ValueError, match=r"config\.environment_options\.impedance.*finite"
        ):
            resolved_config_document(
                replace(config, environment_options={"impedance": array})
            )


def test_compact_run_preserves_order_arrays_and_business_keys_after_relocation(tmp_path):
    config = load_config('tests/configs/hems/ippo_smoke_2node.py')
    owners = np.arange(4096, dtype=np.int32)[::-1]
    fleet = [dict(agent_name=f'agent_{index}', devices=[dict(
        type='battery', capacity=3. + index / 1000)]) for index in range(2048)]
    resolved = resolved_config_document(replace(config, agent_configs=fleet,
        environment_options=dict(owners=owners, calibration={'artifact': 'meter-v2'})))
    bundle = RunBundle.create(tmp_path / 'original', algorithm='ippo',
        environment={'name': 'hems'}, shapes={'agents': len(fleet)},
        normalization=_normalization(), resolved_config=resolved,
        dataset=_dataset(), source=_source(), seeds=_seeds(), runtime={}, details={})
    bundle.update_details({'meter_measurement': array_document(owners.astype(np.float32))})
    relocated = tmp_path / 'relocated'
    shutil.copytree(bundle.path, relocated)
    assert RunBundle.open(relocated).identity == bundle.identity
    details = json.loads((relocated / 'metadata.json').read_text())['details']
    measurement = details['meter_measurement']['__sageflex_artifact__']
    np.testing.assert_array_equal(np.load(relocated / measurement['path']), owners)
    saved = json.loads((relocated / 'resolved_config.json').read_text())['config']
    array_ref = saved['environment_options']['owners']['__sageflex_artifact__']
    np.testing.assert_array_equal(np.load(relocated / array_ref['path']), owners)
    fleet_ref = saved['agent_configs']['__sageflex_artifact__']
    with gzip.open(relocated / fleet_ref['path'], 'rt') as stream:
        assert [json.loads(line) for line in stream] == fleet
    assert len((relocated / 'resolved_config.json').read_bytes()) < 20_000
    assert fingerprint_json(resolved) != fingerprint_json(resolved_config_document(
        replace(config, agent_configs=fleet, environment_options={
            'owners': owners.astype(np.int64), 'calibration': {'artifact': 'meter-v2'}})))
    reordered = replace(config, agent_configs=fleet[::-1], environment_options={
        'owners': owners, 'calibration': {'artifact': 'meter-v2'}})
    assert fingerprint_json(resolved) != fingerprint_json(resolved_config_document(reordered))
    changed = np.load(relocated / array_ref['path'])
    changed[0] += 1
    np.save(relocated / array_ref['path'], changed)
    with pytest.raises(ValueError, match='checksum'):
        RunBundle.open(relocated)


def test_large_special_dtype_keeps_explicit_values_in_config_identity():
    config = load_config('tests/configs/hems/ippo_smoke_2node.py')
    array = jnp.ones(2048, dtype=jnp.bfloat16)
    document = resolved_config_document(replace(config, environment_options={'gain': array}))
    assert document['environment_options']['gain']['array'] == {
        'dtype': 'bfloat16', 'shape': [2048], 'values': [1.] * 2048,
    }


def _normalization() -> NormalizationProvenance:
    return NormalizationProvenance(
        parameters={"demand": {"min": 0.0, "max": 4.0}},
        training_episode_ids=(0, 1),
    )


def _dataset() -> DatasetProvenance:
    return DatasetProvenance(
        release_id="hems-example-v1",
        content_digest="d" * 64,
        portable=True,
        local_cache_key="cache-machine-17",
        local_path="/datasets/hems-example-v1",
        split_episode_ids={"train": (0, 1), "validation": (2,), "test": (3,)},
    )


def _source() -> SourceProvenance:
    return SourceProvenance(
        kind="git_checkout",
        commit="a" * 40,
        package_version=None,
        package_digest=None,
        dirty=False,
        tracked_patch_sha256=None,
        callables=(),
        reconstructable=True,
        non_reconstructable_reasons=(),
    )


def _source_with_config(config_text: str) -> SourceProvenance:
    return replace(
        _source(),
        captured_files={"config.py": hashlib.sha256(config_text.encode()).hexdigest()},
    )


def _seeds() -> SeedRecord:
    return SeedRecord(
        training=1,
        training_episode_order=2,
        evaluation_action=3,
        evaluation_environment=4,
        independent_run=5,
    )


def _create_bundle(
    path: Path, *, config_text: str = "config = {'algorithm': 'ippo'}\n"
) -> RunBundle:
    source = _source_with_config(config_text)
    return RunBundle.create(
        path,
        algorithm="ippo",
        environment={"name": "hems-v1", "network": "copper-plate-v1"},
        shapes={"agents": 2, "observation": [2, 7], "action": [2, 1]},
        normalization=_normalization(),
        resolved_config={"algorithm": "ippo", "episode_length": 8, "seed": 1},
        dataset=_dataset(),
        source=source,
        seeds=_seeds(),
        runtime={"python": "3.12", "jax": {"backend": "cpu"}},
        details={"compile_seconds": 1.25, "steady_seconds": 0.5},
        config_text=config_text,
    )


def _checkpoint(
    bundle: RunBundle, payload: bytes = b"learner-state"
) -> CheckpointRecord:
    return CheckpointRecord(
        identity=bundle.identity,
        learner_bytes=payload,
        runner=RunnerCounters(
            update_count=12,
            sample_count=3_072,
            chunk_count=3,
            schedules={"learning_rate": 1e-4},
        ),
        episode_schedule=EpisodeScheduleSnapshot(
            split="train",
            order=(1, 0),
            cursor=1,
            repeat_count=2,
            batch_size=8,
            seed=11,
            shuffle=True,
            repeat=True,
        ),
        normalization=_normalization(),
    )


def _metric(step: int = 0) -> MetricRecord:
    return MetricRecord(
        kind="train",
        split="train",
        step=step,
        sample_count=step * 64,
        seed=7,
        episode_ids=(0, 1),
        metrics={"economic_cost": 12.5 - step},
        wall_time_seconds=0.25 * step,
    )


def test_canonical_json_has_stable_order_and_rejects_non_finite_values():
    assert canonical_json({"z": 1, "a": [2, 3]}) == b'{"a":[2,3],"z":1}'
    assert fingerprint_json({"a": 1, "b": 2}) == fingerprint_json({"b": 2, "a": 1})

    with pytest.raises(ValueError, match="JSON compliant"):
        canonical_json({"loss": float("nan")})


def test_file_sha256_streams_the_exact_artifact_bytes(tmp_path):
    path = tmp_path / "policy.bin"
    path.write_bytes(b"selected policy")

    assert artifacts.file_sha256(path) == hashlib.sha256(b"selected policy").hexdigest()


def test_resolve_run_artifact_accepts_only_canonical_in_run_files(tmp_path):
    run = tmp_path / "run"
    policy = run / "policies" / "selected.policy"
    policy.parent.mkdir(parents=True)
    policy.write_bytes(b"policy")

    assert (
        artifacts.resolve_run_artifact(
            run,
            "policies/selected.policy",
            label="Selected policy",
        )
        == policy.resolve()
    )
    for invalid in (
        "../outside.policy",
        "/outside.policy",
        "policies//selected.policy",
        "policies\\selected.policy",
    ):
        with pytest.raises(ValueError, match="Selected policy"):
            artifacts.resolve_run_artifact(run, invalid, label="Selected policy")
    with pytest.raises(FileNotFoundError, match="Selected policy"):
        artifacts.resolve_run_artifact(
            run,
            "policies/missing.policy",
            label="Selected policy",
        )


def test_public_json_writer_is_canonical_atomic_and_finite(tmp_path, monkeypatch):
    path = tmp_path / "evaluation.json"
    write_json_document(path, {"z": 2, "a": 1})
    assert path.read_bytes() == b'{"a":1,"z":2}\n'

    with pytest.raises(ValueError, match="JSON compliant"):
        write_json_document(path, {"loss": float("inf")})
    assert path.read_bytes() == b'{"a":1,"z":2}\n'

    def fail_replace(_source, _destination):
        raise OSError("simulated interruption")

    monkeypatch.setattr(artifacts.os, "replace", fail_replace)
    with pytest.raises(OSError, match="interruption"):
        write_json_document(path, {"a": 3})
    assert path.read_bytes() == b'{"a":1,"z":2}\n'


def test_environment_metadata_document_records_specs():
    import numpy as np

    from sageflex.algorithms.api import EnvironmentMetadata
    from sageflex.envs.types import ArraySpec

    metadata = EnvironmentMetadata(
        environment_name="DistNet-v0",
        network_name="DistributionNetwork",
        agent_names=("home_0",),
        observation_specs=(ArraySpec((7,), np.dtype(np.float32)),),
        action_specs=(ArraySpec((1,), np.dtype(np.float32)),),
        global_observation_spec=ArraySpec((9,), np.dtype(np.float32)),
        action_type="continuous",
        action_cardinalities=((),),
        agent_constraint_names=("stored_energy_kWh",),
        global_constraint_names=("voltage",),
    )

    document = environment_metadata_document(metadata)

    assert document["observation_specs"] == [{"shape": [7], "dtype": "float32"}]


@pytest.mark.parametrize("newline", ("\n", "\r\n"))
def test_run_bundle_is_published_with_versioned_canonical_documents(tmp_path, newline):
    config_text = f"config = {{'algorithm': 'ippo'}}{newline}"
    bundle = _create_bundle(tmp_path / "run-001", config_text=config_text)
    assert (bundle.path / "config.py").read_bytes() == config_text.encode("utf-8")

    assert bundle.path.is_dir()
    assert {"checkpoints", "policies", "figures"} <= {
        path.name for path in bundle.path.iterdir() if path.is_dir()
    }
    for file_name in (
        "metadata.json",
        "resolved_config.json",
        "dataset.json",
        "source.json",
    ):
        payload = (bundle.path / file_name).read_bytes()
        document = json.loads(payload)
        assert payload == canonical_json(document) + b"\n"
        assert document["schema_version"] == "1.1.0"
    assert (bundle.path / "config.py").read_text() == (
        "config = {'algorithm': 'ippo'}\n"
    )
    metadata = json.loads((bundle.path / "metadata.json").read_bytes())
    assert metadata["seeds"]["validation"] == []
    assert RunBundle.open(bundle.path).identity == bundle.identity


def test_run_bundle_rejects_an_unknown_document_version(tmp_path):
    bundle = _create_bundle(tmp_path / "run")
    for filename in (
        "metadata.json",
        "resolved_config.json",
        "dataset.json",
        "source.json",
    ):
        path = bundle.path / filename
        document = json.loads(path.read_text())
        original_version = document["schema_version"]
        document["schema_version"] = "99.0.0"
        write_json_document(path, document)
        with pytest.raises(ValueError, match="Unsupported run format"):
            RunBundle.open(bundle.path)
        document["schema_version"] = original_version
        write_json_document(path, document)
    assert RunBundle.open(bundle.path).identity == bundle.identity


def test_run_identity_excludes_output_tracking_and_storage_controls():
    arguments = (
        "ippo",
        {"name": "hems"},
        {"agents": 1},
        _normalization(),
    )
    first = build_run_identity(
        *arguments,
        {
            "seed": 1,
            "learning_rate": 3e-4,
            "runs_directory": "runs/a",
            "run_name": "first",
            "tracking_mode": "disabled",
            "data_storage": "memory",
        },
        _dataset(),
        _source(),
    )
    second = build_run_identity(
        *arguments,
        {
            "seed": 1,
            "learning_rate": 3e-4,
            "runs_directory": "runs/b",
            "run_name": "second",
            "tracking_mode": "offline",
            "data_storage": "disk",
        },
        _dataset(),
        _source(),
    )

    assert first == second


def test_run_bundle_recomputes_identity_instead_of_trusting_metadata(tmp_path):
    bundle = _create_bundle(tmp_path / "run-001")
    dataset_path = bundle.path / "dataset.json"
    document = json.loads(dataset_path.read_text())
    document["dataset"]["content_digest"] = "e" * 64
    dataset_path.write_bytes(canonical_json(document) + b"\n")

    with pytest.raises(ValueError, match="dataset_fingerprint"):
        RunBundle.open(bundle.path)


def test_run_bundle_preserves_old_dataset_identity_without_mapping(tmp_path):
    bundle = _create_bundle(tmp_path / "old-run")
    dataset_path = bundle.path / "dataset.json"
    dataset = json.loads(dataset_path.read_text())
    dataset["dataset"].pop("profile_mapping")
    write_json_document(dataset_path, dataset)
    metadata_path = bundle.path / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    original_hash = fingerprint_json({
        name: dataset["dataset"][name]
        for name in ("release_id", "content_digest", "portable", "split_episode_ids")
    })
    metadata["identity"]["dataset_fingerprint"] = original_hash
    write_json_document(metadata_path, metadata)
    assert RunBundle.open(bundle.path).identity.dataset_fingerprint == original_hash

    dataset["dataset"]["profile_mapping"] = {"sha256": "a" * 64}
    write_json_document(dataset_path, dataset)
    with pytest.raises(ValueError, match="dataset_fingerprint"):
        RunBundle.open(bundle.path)


def test_machine_local_cache_key_does_not_change_scientific_identity():
    first = build_run_identity(
        "ippo", {}, {}, _normalization(), {}, _dataset(), _source()
    )
    second_dataset = replace(
        _dataset(),
        local_cache_key="another-machine-cache",
        local_path="/another-machine/hems-example-v1",
    )
    second = build_run_identity(
        "ippo", {}, {}, _normalization(), {}, second_dataset, _source()
    )

    assert first.dataset_fingerprint == second.dataset_fingerprint


def test_run_bundle_atomically_replaces_runtime_details_without_identity_change(
    tmp_path,
):
    bundle = _create_bundle(tmp_path / "run-001")
    identity = bundle.identity
    details = {
        "compile_seconds": 2.5,
        "steady_seconds": 8.0,
        "updates": 50,
        "samples_per_second": 64_000.0,
    }

    bundle.update_details(details)

    metadata = json.loads((bundle.path / "metadata.json").read_text())
    assert metadata["details"] == details
    assert RunBundle.open(bundle.path).identity == identity


def test_run_bundle_open_rejects_a_tampered_tracked_patch(tmp_path):
    patch = b"diff --git a/example.py b/example.py\n"
    source = replace(
        _source(),
        dirty=True,
        tracked_patch_sha256=hashlib.sha256(patch).hexdigest(),
    )
    destination = tmp_path / "run"
    RunBundle.create(
        destination,
        algorithm="ippo",
        environment={},
        shapes={},
        normalization=_normalization(),
        resolved_config={},
        dataset=_dataset(),
        source=source,
        seeds=_seeds(),
        runtime={},
        details={},
        tracked_source_patch=patch,
    )
    (destination / "source.patch").write_bytes(b"tampered")

    with pytest.raises(ValueError, match="source.patch"):
        RunBundle.open(destination)


def test_run_bundle_open_rejects_tampered_captured_config(tmp_path):
    bundle = _create_bundle(tmp_path / "run")
    (bundle.path / "config.py").write_text("config = {}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Captured source file was modified"):
        RunBundle.open(bundle.path)


def test_run_bundle_open_rejects_undeclared_importable_source(tmp_path):
    bundle = _create_bundle(tmp_path / "run")
    local_source = bundle.path / "local_source"
    local_source.mkdir()
    (local_source / "injected.py").write_text(
        "VALUE = 'not recorded'\n", encoding="utf-8"
    )

    with pytest.raises(ValueError, match="undeclared=.*injected.py"):
        RunBundle.open(bundle.path)


def test_run_bundle_captures_only_declared_local_source_files(tmp_path):
    payload = b"def custom_reward(x):\n    return x\n"
    relative = "local_source/custom/reward.py"
    source = replace(
        _source(),
        captured_files={relative: hashlib.sha256(payload).hexdigest()},
    )
    bundle = RunBundle.create(
        tmp_path / "run",
        algorithm="ippo",
        environment={},
        shapes={},
        normalization=_normalization(),
        resolved_config={},
        dataset=_dataset(),
        source=source,
        seeds=_seeds(),
        runtime={},
        details={},
        local_sources={relative: payload},
    )

    assert (bundle.path / relative).read_bytes() == payload
    (bundle.path / relative).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Captured source file was modified"):
        RunBundle.open(bundle.path)


def test_run_bundle_never_overwrites_an_existing_run(tmp_path):
    destination = tmp_path / "run"
    destination.mkdir()
    marker = destination / "keep"
    marker.write_text("original")

    with pytest.raises(FileExistsError):
        _create_bundle(destination)
    assert marker.read_text() == "original"


def test_checkpoint_roundtrip_restores_host_fields_and_opaque_learner(tmp_path):
    bundle = _create_bundle(tmp_path / "run")
    path = bundle.path / "checkpoints" / "resume_12.msgpack"
    save_checkpoint(path, _checkpoint(bundle))

    restored = load_checkpoint(
        path,
        expected_identity=bundle.identity,
        deserialize_learner=lambda payload: {"decoded": payload.decode()},
    )

    assert restored.learner_state == {"decoded": "learner-state"}
    assert restored.runner.update_count == 12
    assert restored.runner.sample_count == 3_072
    assert restored.runner.chunk_count == 3
    assert restored.episode_schedule == EpisodeScheduleSnapshot(
        split="train",
        order=(1, 0),
        cursor=1,
        repeat_count=2,
        batch_size=8,
        seed=11,
        shuffle=True,
        repeat=True,
    )
    assert restored.normalization == _normalization()


def test_checkpoint_keeps_large_normalization_payload_after_relocation(tmp_path):
    bundle = _create_bundle(tmp_path / 'run')
    stats = np.arange(4096, dtype=np.float32)
    normalization = NormalizationProvenance({'net_demand_max': array_document(stats)}, (0, 1))
    identity = replace(bundle.identity, normalization_fingerprint=fingerprint_json(normalization.to_document()))
    checkpoint = replace(_checkpoint(bundle), identity=identity, normalization=normalization)
    save_checkpoint(tmp_path / 'original' / 'resume.msgpack', checkpoint)
    shutil.copytree(tmp_path / 'original', tmp_path / 'copy')
    restored = load_checkpoint(tmp_path / 'copy' / 'resume.msgpack', expected_identity=identity,
                              deserialize_learner=lambda payload: payload)
    descriptor = restored.normalization.parameters['net_demand_max']['__sageflex_artifact__']
    np.testing.assert_array_equal(np.load(tmp_path / 'copy' / descriptor['path']), stats)
    assert restored.learner_state == b'learner-state'


@pytest.mark.parametrize(
    "field",
    [
        "algorithm",
        "environment_fingerprint",
        "shape_fingerprint",
        "source_fingerprint",
        "dataset_fingerprint",
        "normalization_fingerprint",
        "config_fingerprint",
    ],
)
def test_checkpoint_checks_every_identity_field_before_deserializing(tmp_path, field):
    bundle = _create_bundle(tmp_path / "run")
    path = bundle.path / "checkpoints" / "resume.msgpack"
    save_checkpoint(path, _checkpoint(bundle))
    replacement = "other" if field == "algorithm" else "f" * 64
    expected = replace(bundle.identity, **{field: replacement})
    called = False

    def deserialize(_payload):
        nonlocal called
        called = True
        return object()

    with pytest.raises(ValueError, match=field):
        load_checkpoint(
            path,
            expected_identity=expected,
            deserialize_learner=deserialize,
        )
    assert not called


def test_checkpoint_checks_payload_hash_before_deserializing(tmp_path):
    bundle = _create_bundle(tmp_path / "run")
    path = bundle.path / "checkpoints" / "resume.msgpack"
    save_checkpoint(path, _checkpoint(bundle))
    data = bytearray(path.read_bytes())
    data[-1] ^= 1
    path.write_bytes(data)
    called = False

    def deserialize(_payload):
        nonlocal called
        called = True

    with pytest.raises(ValueError, match="payload hash"):
        load_checkpoint(
            path,
            expected_identity=bundle.identity,
            deserialize_learner=deserialize,
        )
    assert not called


def test_checkpoint_atomic_replace_keeps_previous_file_on_failure(
    tmp_path, monkeypatch
):
    bundle = _create_bundle(tmp_path / "run")
    path = bundle.path / "checkpoints" / "resume.msgpack"
    save_checkpoint(path, _checkpoint(bundle, b"old-state"))
    original = path.read_bytes()

    def fail_replace(_source, _destination):
        raise OSError("simulated interruption")

    monkeypatch.setattr(artifacts.os, "replace", fail_replace)
    with pytest.raises(OSError, match="interruption"):
        save_checkpoint(path, _checkpoint(bundle, b"new-state"))

    assert path.read_bytes() == original
    assert not tuple(path.parent.glob(f".{path.name}.*.tmp"))


@dataclass(frozen=True)
class _ToyPolicyConfig:
    hidden_dim: int
    activation: str


def test_policy_artifact_roundtrip_carries_environment_fingerprint(tmp_path):
    path = tmp_path / "policy.msgpack"
    environment = {"name": "hems-v1", "agents": ["home_0", "home_1"]}
    policy = PolicyArtifact(
        algorithm="ippo",
        parameter_bytes=b"inference-parameters",
        policy_config=_ToyPolicyConfig(hidden_dim=64, activation="tanh"),
    )
    save_policy_artifact(path, policy, environment_metadata=environment)

    def decode(type_name, fields):
        assert type_name.endswith(":_ToyPolicyConfig")
        return _ToyPolicyConfig(**fields)

    restored = load_policy_artifact(
        path,
        expected_algorithm="ippo",
        expected_environment_metadata=environment,
        decode_policy_config=decode,
    )

    assert restored.policy == policy
    assert restored.environment_metadata_fingerprint == (fingerprint_json(environment))
    assert restored.artifact_sha256 == hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("mismatch", ["algorithm", "environment"])
def test_policy_rejects_incompatible_header_before_config_decode(tmp_path, mismatch):
    path = tmp_path / "policy.msgpack"
    environment = {"name": "hems-v1"}
    save_policy_artifact(
        path,
        PolicyArtifact("ippo", b"params", _ToyPolicyConfig(32, "relu")),
        environment_metadata=environment,
    )
    called = False

    def decode(_type_name, _fields):
        nonlocal called
        called = True

    with pytest.raises(ValueError, match="algorithm|environment metadata"):
        load_policy_artifact(
            path,
            expected_algorithm="other" if mismatch == "algorithm" else "ippo",
            expected_environment_metadata=(
                {"name": "other"} if mismatch == "environment" else environment
            ),
            decode_policy_config=decode,
        )
    assert not called


def test_metrics_roundtrip_uses_one_train_and_evaluation_schema(tmp_path):
    path = tmp_path / "metrics.jsonl"
    training = _metric(0)
    evaluation = MetricRecord(
        kind="evaluation",
        split="validation",
        step=10,
        sample_count=640,
        seed=99,
        episode_ids=("day-4",),
        metrics={"economic_cost": 8.25, "constraint_rate": 0.0},
        wall_time_seconds=2.5,
    )
    append_metric(path, training)
    append_metric(path, evaluation)

    assert read_metrics(path) == (training, evaluation)
    assert path.read_bytes().endswith(b"\n")


def test_metrics_truncation_removes_complete_records_newer_than_checkpoint(tmp_path):
    path = tmp_path / "metrics.jsonl"
    for step in (0, 1, 2, 3):
        append_metric(path, _metric(step))
    truncate_metrics(path, max_step=1)

    assert read_metrics(path) == (_metric(0), _metric(1))
    assert path.read_bytes().endswith(b"\n")


def test_source_provenance_marks_lambda_non_reconstructable():
    record = capture_callable_provenance(
        "custom_reward", lambda value: value, repository=Path.cwd()
    )

    assert not record.reconstructable
    assert record.reason == "lambda callables have no importable qualified name"
    assert record.source_sha256 is not None


@pytest.mark.parametrize(
    "untracked_source", (b"", b"src/sageflex/extra_constants.py\n")
)
def test_source_capture_records_current_git_commit_and_dirty_state(
    monkeypatch, untracked_source
):
    run_git = provenance._run_git

    def source_git_query(repository, *arguments):
        if arguments[:3] == ("ls-files", "--others", "--exclude-standard"):
            return untracked_source
        return run_git(repository, *arguments)

    monkeypatch.setattr(provenance, "_run_git", source_git_query)
    source, patch, local_sources = capture_source_provenance(Path.cwd(), {})

    assert source.kind == "git_checkout"
    assert len(source.commit) in {40, 64}
    assert source.package_version is None
    assert source.package_digest is None
    assert type(source.dirty) is bool
    assert source.reconstructable == (not untracked_source)
    if untracked_source:
        assert "Untracked package source" in source.non_reconstructable_reasons[0]
    assert source.tracked_patch_sha256 == (
        hashlib.sha256(patch).hexdigest() if patch is not None else None
    )
    assert local_sources == {}


def test_source_capture_supports_an_installed_package(monkeypatch):
    monkeypatch.setattr(provenance, "_find_git_root", lambda _path: None)

    source, patch, local_sources = capture_source_provenance(
        Path.cwd(),
        {"canonical_json": canonical_json},
    )

    assert source.kind == "installed_package"
    assert source.commit is None
    assert source.package_version
    assert len(source.package_digest) == 64
    assert not source.dirty
    assert source.reconstructable
    assert patch is None
    assert local_sources == {}


def test_source_capture_without_git_preserves_package_and_callable_hashes(
    monkeypatch,
    tmp_path,
):
    callables = {"canonical_json": canonical_json}
    checkout, _, _ = capture_source_provenance(Path.cwd(), callables)
    monkeypatch.setenv("PATH", str(tmp_path))

    source, patch, local_sources = capture_source_provenance(Path.cwd(), callables)

    assert source.kind == "installed_package"
    assert source.commit is None
    assert source.package_digest == checkout.package_tree_sha256
    assert source.package_tree_sha256 == checkout.package_tree_sha256
    assert source.callables[0].source_sha256 == checkout.callables[0].source_sha256
    assert source.reconstructable
    assert patch is None
    assert local_sources == {}


def test_execution_identity_uses_source_content_not_git_or_install_location():
    checkout = replace(_source(), package_tree_sha256="1" * 64)
    wheel = replace(
        checkout,
        kind="installed_package",
        commit=None,
        package_version="0.1.0",
        package_digest="1" * 64,
    )
    changed_docs = replace(
        checkout,
        commit="b" * 40,
        dirty=True,
        tracked_patch_sha256="2" * 64,
    )

    def identity(source):
        return build_run_identity(
            "ippo",
            {"name": "hems"},
            {"agents": 1},
            _normalization(),
            {"seed": 1},
            _dataset(),
            source,
        )

    assert identity(checkout) == identity(wheel) == identity(changed_docs)
    assert checkout.to_document() != wheel.to_document()
    assert identity(checkout) != identity(
        replace(checkout, package_tree_sha256="3" * 64)
    )
    assert identity(checkout) != identity(
        replace(checkout, captured_files={"config.py": "4" * 64})
    )
    # Existing bundles still verify against the exact provenance they saved.
    assert identity(_source()).source_fingerprint == fingerprint_json(
        _source().to_document()
    )


def test_source_capture_rejects_an_untracked_wheel_inside_a_git_repo(
    monkeypatch,
):
    repository = Path.cwd().resolve()
    monkeypatch.setattr(
        provenance,
        "_find_git_root",
        lambda _path: repository,
    )
    monkeypatch.setattr(
        provenance.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(returncode=1),
    )

    assert provenance._tracked_package_git_root(repository) is None


def test_source_capture_copies_an_untracked_config_local_callable(
    tmp_path, monkeypatch
):
    module_name = "phase5_local_reward"
    helper = tmp_path / f"{module_name}.py"
    helper.write_text(
        "def reward(value):\n    return -value\n",
        encoding="utf-8",
    )
    config_path = tmp_path / "experiment.py"
    config_path.write_text(
        f"from {module_name} import reward\nconfig = {{'reward': reward}}\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    reward = _load_config_source(str(config_path))[0]["reward"]
    monkeypatch.setattr(provenance, "_git_tracks", lambda *_args: True)

    source, patch, local_sources = capture_source_provenance(
        Path.cwd(), {"environment.reward": reward}, config_path=config_path
    )

    assert source.callables[0].reconstructable
    assert source.callables[0].config_source_path == (f"local_source/{module_name}.py")
    assert local_sources[f"local_source/{module_name}.py"] == helper.read_bytes()
    config_text = config_path.read_text(encoding="utf-8")
    bundle = RunBundle.create(
        tmp_path / "run",
        algorithm="ippo",
        environment={},
        shapes={},
        normalization=_normalization(),
        resolved_config={"algorithm": "ippo"},
        dataset=_dataset(),
        source=source,
        seeds=_seeds(),
        runtime={},
        details={},
        config_text=config_text,
        tracked_source_patch=patch,
        local_sources=local_sources,
    )
    helper.unlink()
    sys.modules.pop(module_name, None)
    restored_reward = _load_config_source(str(bundle.path / "config.py"))[0]["reward"]
    restored_source, _, restored_files = capture_source_provenance(
        Path.cwd(),
        {"environment.reward": restored_reward},
        config_path=bundle.path / "config.py",
    )

    assert restored_source.to_document() == source.to_document()
    assert restored_files == local_sources


@pytest.mark.parametrize("module_name", ("project_environment", "cfg"))
def test_source_capture_reconstructs_an_isolated_config_local_class(
    tmp_path,
    monkeypatch,
    module_name,
):
    previous_directory = tmp_path / "previous"
    project_directory = tmp_path / "project"
    previous_directory.mkdir()
    project_directory.mkdir()
    (previous_directory / f"{module_name}.py").write_text(
        "from sageflex.envs.hems import HEMS\n\n"
        "class ProjectHEMS(HEMS):\n"
        "    previous_definition = True\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(previous_directory))
    previous_module = importlib.import_module(module_name)
    environment_source = project_directory / f"{module_name}.py"
    class_source = (
        "class ProjectHEMS(HEMS):\n"
        "    @staticmethod\n"
        "    def voltage_limit():\n"
        "        from local_network import voltage_limit\n"
        "        return voltage_limit()\n"
    )
    environment_source.write_text(
        "from sageflex.envs.hems import HEMS\n\n" + class_source,
        encoding="utf-8",
    )
    helper_source = project_directory / "local_network.py"
    helper_source.write_text(
        "def voltage_limit():\n    return 1.05\n",
        encoding="utf-8",
    )
    config_path = project_directory / "experiment.py"
    config_path.write_text(
        f"from {module_name} import ProjectHEMS\n"
        "config = {'environment': ProjectHEMS}\n",
        encoding="utf-8",
    )
    environment_class = _load_config_source(str(config_path))[0]["environment"]
    assert sys.modules[module_name] is previous_module
    assert environment_class is not previous_module.ProjectHEMS

    # Capture a deferred dependency before it has ever been imported or called.
    source, patch, local_sources = capture_source_provenance(
        Path.cwd(),
        {"environment.type": environment_class},
        config_path=config_path,
    )

    callable_record = source.callables[0]
    assert callable_record.reconstructable
    assert callable_record.config_source_path == f"local_source/{module_name}.py"
    assert (
        callable_record.source_sha256
        == hashlib.sha256(class_source.encode("utf-8")).hexdigest()
    )
    assert local_sources["local_source/local_network.py"] == helper_source.read_bytes()
    bundle = RunBundle.create(
        tmp_path / "run",
        algorithm="ippo",
        environment={},
        shapes={},
        normalization=_normalization(),
        resolved_config={"algorithm": "ippo"},
        dataset=_dataset(),
        source=source,
        seeds=_seeds(),
        runtime={},
        details={},
        config_text=config_path.read_text(encoding="utf-8"),
        tracked_source_patch=patch,
        local_sources=local_sources,
    )
    project_directory.rename(tmp_path / "original project held aside")
    moved_run = tmp_path / "relocated run with spaces"
    bundle.path.rename(moved_run)
    bundle = RunBundle.open(moved_run)
    restored_environment_class = _load_config_source(str(bundle.path / "config.py"))[0][
        "environment"
    ]
    assert restored_environment_class.voltage_limit() == 1.05
    assert sys.modules[module_name] is previous_module
    assert "local_network" not in sys.modules
    restored_source, _, restored_files = capture_source_provenance(
        Path.cwd(),
        {"environment.type": restored_environment_class},
        config_path=bundle.path / "config.py",
    )

    assert restored_source.to_document() == source.to_document()
    assert restored_files == local_sources
    sys.modules.pop(module_name, None)


def test_config_source_capture_skips_checkout_local_site_packages(
    tmp_path, monkeypatch
):
    site_packages = tmp_path / ".venv" / "lib" / "site-packages"
    site_packages.mkdir(parents=True)
    (site_packages / "third_party.py").write_text("VALUE = 1\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(site_packages))
    project = tmp_path / "project"
    project.mkdir()
    config_path = project / "experiment.py"
    config_path.write_text(
        "import third_party\n\nconfig = {'value': third_party.VALUE}\n",
        encoding="utf-8",
    )

    captured = provenance._capture_config_local_modules(
        config_path,
        source_root=tmp_path,
    )

    assert captured == {}


def test_runtime_callables_records_the_environment_resolved_device_specs():
    environment = SimpleNamespace(
        network=SimpleNamespace(),
        device_specs=(
            SimpleNamespace(
                type_name="project_device",
                block_class=_RuntimeCustomBlock,
            ),
        ),
    )
    algorithm_definition = SimpleNamespace(
        learn=_RuntimeCustomBlock,
        build_learner=_RuntimeCustomBlock,
        load_policy=_RuntimeCustomBlock,
        decode_policy_config=_RuntimeCustomBlock,
    )

    callables = collect_runtime_callables(
        SimpleNamespace(
            environment=environment,
            algorithm_definition=algorithm_definition,
            episode_provider=_RuntimeCustomBlock(),
            config=SimpleNamespace(episode_provider_factory=_RuntimeCustomBlock),
        )
    )

    assert {
        name: value for name, value in callables.items() if name.startswith("device.")
    } == {"device.project_device": _RuntimeCustomBlock}
    assert callables["provider.type"] is _RuntimeCustomBlock
    assert callables["provider.factory"] is _RuntimeCustomBlock


def test_evaluation_metric_replacement_is_idempotent_and_seed_local(tmp_path):
    path = tmp_path / "metrics.jsonl"
    append_metric(path, _metric(0))
    seed_1 = replace(
        _metric(4),
        kind="evaluation",
        split="test",
        seed=1,
        evaluation_id="a" * 64,
    )
    seed_2 = replace(seed_1, seed=2, metrics={"economic_cost": 9.0})
    artifacts.replace_evaluation_metrics(path, (seed_1, seed_2))
    replacement = replace(seed_1, metrics={"economic_cost": 7.0})

    artifacts.replace_evaluation_metrics(path, (replacement,))
    artifacts.replace_evaluation_metrics(path, (replacement,))

    assert read_metrics(path) == (_metric(0), seed_2, replacement)


def test_distinct_evaluation_protocols_do_not_replace_each_other(tmp_path):
    path = tmp_path / "metrics.jsonl"
    full = replace(
        _metric(4),
        kind="evaluation",
        split="test",
        seed=1,
        evaluation_id="a" * 64,
    )
    smoke = replace(full, evaluation_id="b" * 64)

    artifacts.replace_evaluation_metrics(path, (full,))
    artifacts.replace_evaluation_metrics(path, (smoke,))

    assert read_metrics(path) == (full, smoke)
