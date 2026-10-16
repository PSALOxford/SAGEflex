"""Tests for the official sweep-to-run lifecycle adapter."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
from types import ModuleType, SimpleNamespace

import pytest

from sageflex.experiments import sweep_runner
from sageflex.experiments.artifacts import (
    MetricRecord,
    _identity_config_document,
    append_metric,
    fingerprint_json,
)
from sageflex.experiments.provenance import resolved_config_document
from sageflex.experiments.sweep_runner import (
    SweepFinalEvaluation,
    SweepRunValidator,
    SweepTrainingRun,
    _runner_context,
    _run_or_resume_training,
    _write_generated_config,
)
from sageflex.experiments.sweeps import Grid, SweepSpec, run_sweep
from sageflex.utils.config_loader import load_config


ROOT = Path(__file__).resolve().parents[3]
BASE_CONFIG = ROOT / "conf" / "hems" / "ippo_quickstart.py"


def test_sweep_files_import_their_own_sibling_parameters(tmp_path):
    original_path = sys.path.copy()
    foreign_parameters = ModuleType("sweep_parameters")
    previous_parameters = sys.modules.get("sweep_parameters")
    sys.modules["sweep_parameters"] = foreign_parameters
    try:
        for index, rate in enumerate((0.001, 0.003)):
            project = tmp_path / str(index)
            project.mkdir()
            (project / "sweep_parameters.py").write_text(
                f"RATE = {rate!r}\n", encoding="utf-8",
            )
            source = project / "sweep.py"
            source.write_text(
                "from sageflex.experiments.sweeps import Grid, SweepSpec\n"
                "from sweep_parameters import RATE\n"
                f"sweep = SweepSpec(base_config_path={str(BASE_CONFIG)!r}, "
                "parameters={'learning_rate': Grid((RATE,))}, "
                "train_seeds=(3,), seed_aggregation='mean', "
                "min_successful_seeds=1, candidate_count=1, sampler_seed=17, "
                "execution='sequential')\n",
                encoding="utf-8",
            )
            spec = sweep_runner.load_sweep_spec(source)
            assert spec.parameters["learning_rate"] == Grid((rate,))
            assert sys.modules["sweep_parameters"] is foreign_parameters
            assert sys.path == original_path
    finally:
        if previous_parameters is None:
            sys.modules.pop("sweep_parameters", None)
        else:
            sys.modules["sweep_parameters"] = previous_parameters


@pytest.mark.parametrize("num_parallel_seeds", (1, 2))
def test_repeated_candidates_do_not_duplicate_run_timings(
    tmp_path, verified_profile_data, num_parallel_seeds,
):
    seeds = (3,) if num_parallel_seeds == 1 else (3, 7, 11)
    base_config = _write_preflight_config(tmp_path, verified_profile_data)
    base_config.write_text(
        base_config.read_text(encoding="utf-8")
        + "\nconfig.update(hours=1, num_parallel_envs=2, "
        "steps_per_environment_per_update=4, training_updates=2, "
        "updates_per_chunk=1, hidden_dim=4, ppo_epochs=1, "
        "validation_seeds=(11,), tracking_mode='disabled')\n",
        encoding="utf-8",
    )
    sweep_file = tmp_path / "sweep.py"
    sweep_file.write_text(
        "from sageflex.experiments.sweeps import Choice, SweepSpec\n"
        f"sweep = SweepSpec(base_config_path={base_config.name!r}, "
        "parameters={'learning_rate': Choice((0.001,))}, "
        f"train_seeds={seeds!r}, num_parallel_seeds={num_parallel_seeds}, "
        "seed_aggregation='mean', min_successful_seeds=1, "
        "candidate_count=2, sampler_seed=19, execution='sequential')\n",
        encoding="utf-8",
    )
    output = tmp_path / "sweep-output"
    sweep_runner.run_sweep_file(
        sweep_file, output_directory=output, final_evaluation=False,
    )

    report = json.loads((output / "compilation_groups.json").read_text())
    assert len(report["run_identities"]) == len(seeds)
    assert len(report["groups"]) == 1
    group = next(iter(report["groups"].values()))
    assert group["run_count"] == len(seeds)
    assert len(group["compile_seconds"]) == len(group["steady_seconds"]) == len(seeds)


def test_generated_child_config_round_trips_overrides_and_selection(tmp_path):
    path = _write_generated_config(
        tmp_path / "sweep",
        BASE_CONFIG,
        {
            "algorithm.learning_rate": 0.0125,
            "constraint_penalties.soc_step": 7.0,
        },
        13,
        stage="selection",
        candidate_id=None,
    )

    config = load_config(str(path))
    assert config.learning_rate == 0.0125
    assert config.constraint_penalties["soc_step"] == 7.0
    assert config.validation_fraction == 0.25
    assert config.selection_strategy == "validation"
    assert config.validation_seeds == (11, 23, 47)
    assert config.seed == 13
    assert config.constraint_mode == "soft"
    assert config.config_source_path == str(path.resolve())
    assert config.runs_directory == str((tmp_path / "sweep" / "runs").resolve())


def test_generated_config_copies_a_config_local_environment(tmp_path):
    project_directory = tmp_path / "project"
    project_directory.mkdir()
    environment_source = project_directory / "env.py"
    environment_source.write_text(
        "from sageflex.envs.hems import HEMS\n\n"
        "class ProjectHEMS(HEMS):\n"
        "    pass\n",
        encoding="utf-8",
    )
    base_config = project_directory / "ippo.py"
    base_config.write_text(
        BASE_CONFIG.read_text(encoding="utf-8").rstrip()
        + "\n\nfrom env import ProjectHEMS\n"
        + "config['environment'] = ProjectHEMS\n",
        encoding="utf-8",
    )

    generated_path = _write_generated_config(
        tmp_path / "sweep",
        base_config,
        {},
        13,
        stage="selection",
        candidate_id=None,
    )

    copied_source = generated_path.parent / "local_source" / "env.py"
    assert copied_source.read_bytes() == environment_source.read_bytes()
    generated_config = load_config(str(generated_path))
    assert generated_config.environment.__name__ == "ProjectHEMS"


def test_generated_config_copies_a_project_local_algorithm(tmp_path):
    project_directory = tmp_path / "project"
    project_directory.mkdir()
    algorithm_source = project_directory / "algorithm.py"
    algorithm_source.write_text(
        "from dataclasses import dataclass\n"
        "from sageflex.algorithms import AlgorithmDefinition\n"
        "from sageflex.algorithms.ippo import TrainingConfig as IPPOConfig\n\n"
        "@dataclass(frozen=True)\n"
        "class ProjectConfig(IPPOConfig):\n"
        "    pass\n\n"
        "def build(config, env):\n"
        "    raise NotImplementedError\n\n"
        "def load_policy(artifact, metadata):\n"
        "    raise NotImplementedError\n\n"
        "def decode_policy_config(type_name, fields):\n"
        "    raise NotImplementedError\n\n"
        "DEFINITION = AlgorithmDefinition(\n"
        "    name='project_ippo',\n"
        "    config_class=ProjectConfig,\n"
        "    build_learner=build,\n"
        "    load_policy=load_policy,\n"
        "    decode_policy_config=decode_policy_config,\n"
        "    constraint_mode='soft',\n"
        ")\n",
        encoding="utf-8",
    )
    base_config = project_directory / "experiment.py"
    base_config.write_text(
        BASE_CONFIG.read_text(encoding="utf-8")
        .replace(
            "from sageflex.algorithms.ippo import IPPO",
            "from algorithm import DEFINITION",
            1,
        )
        .replace("algorithm=IPPO", "algorithm=DEFINITION", 1),
        encoding="utf-8",
    )

    generated_path = _write_generated_config(
        tmp_path / "sweep",
        base_config,
        {},
        13,
        stage="selection",
        candidate_id=None,
    )

    copied_source = generated_path.parent / "local_source" / "algorithm.py"
    assert copied_source.read_bytes() == algorithm_source.read_bytes()
    generated_config = load_config(str(generated_path))
    assert generated_config.algorithm.name == "project_ippo"
    assert generated_config.algorithm_name == "project_ippo"


@pytest.mark.parametrize("symlink_kind", ("parent", "file"))
def test_generated_config_rejects_symlinked_local_source_targets(
    tmp_path, symlink_kind
):
    project_directory = tmp_path / "project"
    project_directory.mkdir()
    environment_source = project_directory / "env.py"
    environment_source.write_text(
        "from sageflex.envs.hems import HEMS\n\n"
        "class ProjectHEMS(HEMS):\n"
        "    pass\n",
        encoding="utf-8",
    )
    base_config = project_directory / "ippo.py"
    base_config.write_text(
        BASE_CONFIG.read_text(encoding="utf-8").rstrip()
        + "\n\nfrom env import ProjectHEMS\n"
        + "config['environment'] = ProjectHEMS\n",
        encoding="utf-8",
    )
    config_directory = tmp_path / "sweep" / "configs"
    config_directory.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    if symlink_kind == "parent":
        (config_directory / "local_source").symlink_to(
            outside,
            target_is_directory=True,
        )
        outside_source = outside / "env.py"
    else:
        local_source = config_directory / "local_source"
        local_source.mkdir()
        outside_source = outside / "env.py"
        outside_source.write_bytes(environment_source.read_bytes())
        (local_source / "env.py").symlink_to(outside_source)

    with pytest.raises(ValueError, match="symbolic link"):
        _write_generated_config(
            tmp_path / "sweep",
            base_config,
            {},
            13,
            stage="selection",
            candidate_id=None,
        )

    assert outside_source.exists() is (symlink_kind == "file")


@pytest.mark.parametrize(
    "field",
    (
        "seed",
        "num_agents",
        "run_name",
        "runs_directory",
        "constraint_mode",
        "feasibility_tolerance",
        "selection_strategy",
        "config_source_path",
        "training_episode_order_seed",
        "test_fraction",
        "validation_fraction",
        "hours",
        "dt",
        "episode_length",
        "profile_assignments.path",
        "evaluation_seed",
        "data_storage",
        "log_each_update",
        "checkpoint_interval_chunks",
        "tracking_mode",
        "tracking_entity",
        "tracking_project",
        "updates_per_chunk",
        "validation_interval_chunks",
        "validation_seeds",
    ),
)
@pytest.mark.parametrize("prefix", ("", "algorithm."))
def test_generated_config_rejects_locked_sweep_fields_and_aliases(
    tmp_path,
    field,
    prefix,
):
    with pytest.raises(ValueError, match="cannot be swept"):
        _write_generated_config(
            tmp_path / "sweep",
            BASE_CONFIG,
            {f"{prefix}{field}": 1},
            3,
            stage="selection",
            candidate_id=None,
        )


def test_generated_config_rejects_override_alias_collisions(tmp_path):
    with pytest.raises(ValueError, match="aliases"):
        _write_generated_config(
            tmp_path / "sweep",
            BASE_CONFIG,
            {"learning_rate": 0.1, "algorithm.learning_rate": 0.2},
            3,
            stage="selection",
            candidate_id=None,
        )


@pytest.mark.parametrize("prefix", ("", "algorithm."))
def test_generated_config_allows_profile_assignment_sweep_paths(tmp_path, prefix):
    path = _write_generated_config(
        tmp_path / "sweep",
        BASE_CONFIG,
        {f"{prefix}profile_assignments.assignment.agents": "unique"},
        3,
        stage="selection",
        candidate_id=None,
    )

    assert load_config(str(path)).profile_assignments["assignment"]["agents"] == "unique"


def test_deterministic_training_reuses_a_completed_orphan_run(
    tmp_path,
    monkeypatch,
):
    run_directory = tmp_path / "completed-run"
    run_directory.mkdir()
    (run_directory / "metadata.json").write_text(
        json.dumps({"details": {"status": "completed"}}),
        encoding="utf-8",
    )
    expected = object()
    monkeypatch.setattr(
        sweep_runner.RunBundle,
        "open",
        lambda _path: expected,
    )

    def fail_training(*_args, **_kwargs):
        raise AssertionError("completed orphan run was trained twice")

    monkeypatch.setattr(
        "sageflex.experiments.training.run_training",
        fail_training,
    )

    result = _run_or_resume_training(
        ((object(), BASE_CONFIG, run_directory),),
        sweep_id="sweep-1",
        data_path=tmp_path / "data" / "profiles",
    )

    assert result == (expected,)


def test_official_gpu_child_rejects_cpu_fallback(tmp_path, monkeypatch):
    sweep = tmp_path / "sweep"
    base_config = _write_preflight_config(
        tmp_path,
        ROOT / "src" / "sageflex" / "data" / "envs" / "example_device_data",
    )
    sweep.mkdir()
    (sweep / "sweep.json").write_text(
        json.dumps(
            {
                "sweep_id": "sweep-1",
                "spec": {"parameters": {"learning_rate": {}}},
            }
        ),
        encoding="utf-8",
    )

    def train_on_cpu(planned, **_kwargs):
        _, _, run_directory = planned[0]
        run_directory.mkdir(parents=True)
        (run_directory / "metadata.json").write_text(
            json.dumps(
                {
                    "runtime": {
                        "jax": {"backend": "cpu", "devices": [{"id": 0}]}
                    }
                }
            ),
            encoding="utf-8",
        )
        return (SimpleNamespace(
            identity=SimpleNamespace(
                fingerprint="a" * 64,
                dataset_fingerprint="b" * 64,
                config_fingerprint="c" * 64,
            )
        ),)

    monkeypatch.setattr(
        sweep_runner,
        "_run_or_resume_training",
        train_on_cpu,
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")

    with pytest.raises(RuntimeError, match="did not run on exactly one GPU"):
        SweepTrainingRun(
            str(sweep),
            "soft",
            None,
        )(str(base_config), {"learning_rate": 0.001}, 3, 0)


def _completed_child_record(run_directory: Path) -> dict:
    return {
        "run_directory": str(run_directory),
        "seed": 3,
        "overrides": {"learning_rate": 0.001},
        "run_identity": "a" * 64,
        "dataset_fingerprint": "b" * 64,
        "config_fingerprint": "c" * 64,
        "candidate_config_fingerprint": "d" * 64,
        "base_config_fingerprint": "e" * 64,
        "compilation_signature": "compile-signature",
        "validation_value": 1.5,
        "normalized_constraint_violation": 0.0,
        "feasible": None,
    }


def _write_validation_selection_fixture(
    run_directory: Path,
    *,
    strategy: str,
    rows: tuple[tuple[int, float], ...],
) -> None:
    run_directory.mkdir()
    score = sum(value for _, value in rows) / len(rows)
    (run_directory / "selection.json").write_text(
        json.dumps(
            {
                "strategy": strategy,
                "constraint_mode": "soft",
                "split": "validation",
                "rule": "maximize_episode_return",
                "metric": "episode_return_mean",
                "direction": "maximize",
                "seed_aggregation": "mean",
                "validation_seeds": [3, 7],
                "score": score,
                "normalized_constraint_violation": 0.0,
                "step": 4,
            }
        ),
        encoding="utf-8",
    )
    for seed, value in rows:
        append_metric(
            run_directory / "metrics.jsonl",
            MetricRecord(
                kind="evaluation",
                split="validation",
                step=4,
                sample_count=1,
                seed=seed,
                episode_ids=(5,),
                metrics={
                    "episode_return_mean": value,
                    "economic_cost_mean": value,
                    "normalized_constraint_violation_mean": 0.0,
                },
                wall_time_seconds=0.1,
            ),
        )


def test_selected_validation_score_rejects_duplicate_seed_rows(tmp_path):
    run_directory = tmp_path / "run"
    _write_validation_selection_fixture(
        run_directory,
        strategy="validation",
        rows=((3, 1.0), (7, 2.0), (3, 3.0)),
    )

    with pytest.raises(ValueError, match="complete validation seed set"):
        sweep_runner._read_selected_validation_metric(
            run_directory,
            "soft",
            None,
        )


def test_selected_validation_score_requires_validation_strategy(tmp_path):
    run_directory = tmp_path / "run"
    _write_validation_selection_fixture(
        run_directory,
        strategy="final",
        rows=((3, 1.0), (7, 2.0)),
    )

    with pytest.raises(ValueError, match="complete validation seed set"):
        sweep_runner._read_selected_validation_metric(
            run_directory,
            "soft",
            None,
        )


def test_selected_validation_score_rejects_missing_selection_contract(tmp_path):
    run_directory = tmp_path / "run"
    _write_validation_selection_fixture(
        run_directory,
        strategy="validation",
        rows=((3, 1.0), (7, 2.0)),
    )
    selection_path = run_directory / "selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    for field in ("strategy", "seed_aggregation", "validation_seeds"):
        selection.pop(field)
    selection_path.write_text(json.dumps(selection), encoding="utf-8")

    with pytest.raises(ValueError, match="complete validation seed set"):
        sweep_runner._read_selected_validation_metric(
            run_directory,
            "soft",
            None,
        )


def _write_compilation_fixture(
    path: Path,
    *,
    backend: str = "gpu",
    device_kind: str = "NVIDIA Test GPU",
    device_id: int = 0,
    jax_version: str = "0.9.2",
    matmul_precision: str = "None",
) -> None:
    path.mkdir()
    metadata = {
        "algorithm": "ippo",
        "environment": {"environment_name": "HEMS-v0"},
        "shapes": {"episode_batch": {"agent": [1, 1, 8]}},
        "runtime": {
            "jax": {
                "backend": backend,
                "default_matmul_precision": matmul_precision,
                "default_prng_impl": "threefry2x32",
                "devices": [
                    {
                        "id": device_id,
                        "kind": device_kind,
                        "platform": backend,
                        "process_index": 0,
                    }
                ],
                "enable_x64": False,
                "platform_version": "test-platform-1",
            },
            "packages": {
                "jax": jax_version,
                "jaxlib": "0.9.2",
            },
        },
    }
    (path / "metadata.json").write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )
    (path / "resolved_config.json").write_text(
        json.dumps(
            {
                "config": {
                    "hidden_dim": 16,
                    "seed": 3,
                    "tracking_mode": "disabled",
                }
            }
        ),
        encoding="utf-8",
    )


def test_compilation_signature_separates_compile_runtime_contracts(
    tmp_path,
):
    gpu_0 = tmp_path / "gpu-0"
    gpu_1 = tmp_path / "gpu-1"
    cpu = tmp_path / "cpu"
    newer_jax = tmp_path / "newer-jax"
    highest_precision = tmp_path / "highest-precision"
    _write_compilation_fixture(gpu_0, device_id=0)
    _write_compilation_fixture(gpu_1, device_id=1)
    _write_compilation_fixture(
        cpu,
        backend="cpu",
        device_kind="x86_64",
    )
    _write_compilation_fixture(newer_jax, jax_version="0.9.3")
    _write_compilation_fixture(
        highest_precision,
        matmul_precision="highest",
    )

    signature = sweep_runner._compilation_signature(gpu_0)
    assert sweep_runner._compilation_signature(gpu_1) == signature
    assert sweep_runner._compilation_signature(cpu) != signature
    assert sweep_runner._compilation_signature(newer_jax) != signature
    assert sweep_runner._compilation_signature(highest_precision) != signature


def test_official_child_validator_rejects_a_replaced_run_bundle(
    tmp_path,
    monkeypatch,
):
    sweep = tmp_path / "sweep"
    run = tmp_path / "run"
    sweep.mkdir()
    run.mkdir()
    (sweep / "sweep.json").write_text(
        json.dumps({"spec": {"parameters": {"learning_rate": {}}}}),
        encoding="utf-8",
    )
    record = _completed_child_record(run)
    monkeypatch.setattr(
        sweep_runner.RunBundle,
        "open",
        lambda _path: SimpleNamespace(
            identity=SimpleNamespace(
                fingerprint="f" * 64,
                dataset_fingerprint=record["dataset_fingerprint"],
                config_fingerprint=record["config_fingerprint"],
            )
        ),
    )

    with pytest.raises(ValueError, match="run_identity does not match"):
        SweepRunValidator(
            str(sweep),
            "soft",
            None,
        )(record)


def test_official_child_validator_rejects_an_ignored_override(
    tmp_path,
    monkeypatch,
):
    sweep = tmp_path / "sweep"
    run = tmp_path / "run"
    sweep.mkdir()
    run.mkdir()
    (sweep / "sweep.json").write_text(
        json.dumps({"spec": {"parameters": {"learning_rate": {}}}}),
        encoding="utf-8",
    )
    (run / "resolved_config.json").write_text(
        json.dumps({"config": {"learning_rate": 0.02}}),
        encoding="utf-8",
    )
    record = _completed_child_record(run)
    monkeypatch.setattr(
        sweep_runner.RunBundle,
        "open",
        lambda _path: SimpleNamespace(
            identity=SimpleNamespace(
                fingerprint=record["run_identity"],
                dataset_fingerprint=record["dataset_fingerprint"],
                config_fingerprint=record["config_fingerprint"],
            )
        ),
    )

    with pytest.raises(ValueError, match="ignored requested override"):
        SweepRunValidator(
            str(sweep),
            "soft",
            None,
        )(record)


def test_official_two_seed_sweep_normalizes_only_the_training_seed(
    tmp_path,
    monkeypatch,
):
    sweep = tmp_path / "sweep"
    base_config = _write_preflight_config(
        tmp_path / "base-checkout",
        ROOT / "src" / "sageflex" / "data" / "envs" / "example_device_data",
    )
    spec = SweepSpec(
        base_config_path=str(base_config),
        parameters={"learning_rate": Grid((0.001,))},
        train_seeds=(3, 7),
        constraint_mode="soft",
        feasibility_tolerance=None,
        seed_aggregation="mean",
        min_successful_seeds=2,
        candidate_count=1,
        sampler_seed=0,
        execution="sequential",
        compilation_signature="hems-a1-t96",
    )

    def materialize_run(planned, *, data_path, **_kwargs):
        config, _, run_directory = planned[0]
        assert data_path == base_config.parent / "data" / "profiles"
        run_directory.mkdir(parents=True)
        document = resolved_config_document(config)
        (run_directory / "resolved_config.json").write_text(
            json.dumps({"schema_version": "1.0.0", "config": document}),
            encoding="utf-8",
        )
        (run_directory / "metadata.json").write_text("{}", encoding="utf-8")
        config_fingerprint = fingerprint_json(
            _identity_config_document(document)
        )
        return (SimpleNamespace(
            identity=SimpleNamespace(
                fingerprint=fingerprint_json(
                    {"config_fingerprint": config_fingerprint}
                ),
                dataset_fingerprint=context["parent_lock"][
                    "dataset_fingerprint"
                ],
                config_fingerprint=config_fingerprint,
            )
        ),)

    monkeypatch.setattr(
        sweep_runner,
        "_run_or_resume_training",
        materialize_run,
    )
    monkeypatch.setattr(
        sweep_runner,
        "_read_selected_validation_metric",
        lambda *_args: sweep_runner._SelectedValidationMetric(1.0, 0.0, None),
    )
    monkeypatch.setattr(
        sweep_runner,
        "_compilation_signature",
        lambda _run_directory: "hems-a1-t96",
    )
    context = _runner_context(spec)

    run_sweep(
        sweep,
        spec,
        run_child=SweepTrainingRun(
            str(sweep),
            spec.constraint_mode,
            spec.feasibility_tolerance,
        ),
        context_identity=context,
    )

    children = [
        json.loads(line)
        for line in (sweep / "child_runs.jsonl").read_text().splitlines()
    ]
    candidate = json.loads((sweep / "candidates.jsonl").read_text())
    selection = json.loads((sweep / "selection.json").read_text())
    assert len({child["config_fingerprint"] for child in children}) == 2
    assert len(
        {child["candidate_config_fingerprint"] for child in children}
    ) == 1
    assert candidate["candidate_config_fingerprint"] == children[0][
        "candidate_config_fingerprint"
    ]
    assert selection["candidate_config_fingerprint"] == candidate[
        "candidate_config_fingerprint"
    ]
    assert {child["base_config_fingerprint"] for child in children} == {
        context["parent_lock"]["base_resolved_config_fingerprint"]
    }


def _write_preflight_config(
    root: Path,
    dataset: Path,
    *,
    helper_module: str | None = None,
) -> Path:
    from sageflex.data.setup import initialise_data_package
    from sageflex.data.verification import verify_data_package

    del dataset
    (root / "src" / "sageflex").mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text(
        "[project]\nname = 'sageflex-test'\n",
        encoding="utf-8",
    )
    dataset = root / "data" / "profiles"
    answers = iter(("24", "15", "8", "no"))
    initialise_data_package(
        dataset,
        input_fn=lambda _: next(answers),
        print_fn=lambda _: None,
    )
    verify_data_package(dataset, print_fn=lambda _: None)
    path = root / "sweep_base.py"
    lines = [
        BASE_CONFIG.read_text(encoding="utf-8").rstrip(),
        "config['data_path'] = 'profiles'",
        "config['validation_fraction'] = 0.25",
    ]
    if helper_module is not None:
        lines.extend(
            (
                f"from {helper_module} import HIDDEN_DIM",
                "config['hidden_dim'] = HIDDEN_DIM",
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _preflight_spec(config: Path) -> SweepSpec:
    return SweepSpec(
        base_config_path=str(config),
        parameters={"learning_rate": Grid((0.001,))},
        train_seeds=(3,),
        constraint_mode="soft",
        feasibility_tolerance=None,
        seed_aggregation="mean",
        min_successful_seeds=1,
        candidate_count=1,
        sampler_seed=0,
        execution="sequential",
        compilation_signature="hems-a1-t96",
    )


def _write_locked_final_fixture(
    tmp_path: Path,
    *,
    helper_module: str | None = None,
) -> SimpleNamespace:
    dataset = (
        ROOT / "src" / "sageflex" / "data" / "envs" / "example_device_data"
    )
    base_config = _write_preflight_config(tmp_path, dataset)
    if helper_module is not None:
        with base_config.open("a", encoding="utf-8") as stream:
            stream.write(
                f"from {helper_module} import research_hook\n"
                "config['environment_options'] = {'research_hook': research_hook}\n"
            )
    sweep = tmp_path / "sweep"
    selected_run = tmp_path / "selected-run"
    sweep.mkdir()
    selected_run.mkdir()
    overrides = {"learning_rate": 0.001}
    selected_path = _write_generated_config(
        sweep,
        base_config,
        overrides,
        3,
        stage="selection",
        candidate_id=None,
    )
    selected_config = resolved_config_document(load_config(str(selected_path)))
    selected_scientific = _identity_config_document(selected_config)
    assert selected_scientific.pop("seed") == 3
    selected_base = dict(selected_scientific)
    selected_base.pop("learning_rate")
    source = sweep_runner._source_identity(base_config)
    (sweep / "sweep.json").write_text(
        json.dumps(
            {
                "context_identity": {"source": source},
                "spec": {
                    "train_seeds": [3],
                    "final_fit_data": "train_only",
                    "parameters": {"learning_rate": {}},
                },
            }
        ),
        encoding="utf-8",
    )
    (sweep / "selection.json").write_text(
        json.dumps(
            {
                "locked": True,
                "sweep_id": "sweep-1",
                "validation_objective": "validation/episode_return_mean",
                "direction": "maximize",
                "dataset_fingerprint": "d" * 64,
                "candidate_config_fingerprint": fingerprint_json(
                    selected_scientific
                ),
                "base_config_fingerprint": fingerprint_json(selected_base),
            }
        ),
        encoding="utf-8",
    )
    (sweep / "child_runs.jsonl").write_text(
        json.dumps(
            {
                "candidate_id": "candidate-1",
                "status": "completed",
                "run_directory": str(selected_run),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (selected_run / "resolved_config.json").write_text(
        json.dumps({"schema_version": "1.0.0", "config": selected_config}),
        encoding="utf-8",
    )
    (selected_run / "dataset.json").write_text(
        json.dumps(
            {
                "dataset": {
                    "content_digest": "c" * 64,
                    "split_episode_ids": {
                        "train": [0, 1, 2, 3, 4],
                        "validation": [5],
                        "test": [6, 7],
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    return SimpleNamespace(
        sweep=sweep,
        selected_run=selected_run,
        base_config=base_config,
        overrides=overrides,
        source=source,
    )


@pytest.mark.parametrize("drift", ("resolved_config", "helper_source"))
def test_final_fit_rejects_post_selection_intent_drift_before_training(
    tmp_path,
    monkeypatch,
    drift,
):
    helper = None
    module_name = "final_fit_helper"
    if drift == "helper_source":
        helper = tmp_path / f"{module_name}.py"
        helper.write_text(
            "def research_hook(value):\n    return value + 1\n",
            encoding="utf-8",
        )
        monkeypatch.syspath_prepend(str(tmp_path))
    fixture = _write_locked_final_fixture(
        tmp_path,
        helper_module=(module_name if helper is not None else None),
    )
    if drift == "resolved_config":
        with fixture.base_config.open("a", encoding="utf-8") as stream:
            stream.write("config['hidden_dim'] = 128\n")
        monkeypatch.setattr(
            sweep_runner,
            "_source_identity",
            lambda _path: fixture.source,
        )
        message = "Final-fit resolved config differs"
    else:
        assert helper is not None
        helper.write_text(
            "def research_hook(value):\n    return value + 100\n",
            encoding="utf-8",
        )
        sys.modules.pop(module_name, None)
        message = "source identity changed"

    monkeypatch.setattr(
        sweep_runner.RunBundle,
        "open",
        lambda _path: SimpleNamespace(
            identity=SimpleNamespace(dataset_fingerprint="d" * 64)
        ),
    )
    training_calls = []
    evaluation_calls = []
    monkeypatch.setattr(
        sweep_runner,
        "_run_or_resume_training",
        lambda *_args, **_kwargs: training_calls.append("train"),
    )
    evaluation_module = ModuleType("sageflex.experiments.evaluation")
    evaluation_module.run_evaluation = lambda *_args: evaluation_calls.append(
        "evaluate"
    )
    monkeypatch.setitem(
        sys.modules,
        "sageflex.experiments.evaluation",
        evaluation_module,
    )

    with pytest.raises(ValueError, match=message):
        SweepFinalEvaluation(str(fixture.sweep))(
            str(fixture.base_config),
            fixture.overrides,
            "candidate-1",
        )
    assert training_calls == []
    assert evaluation_calls == []


def _initialize_failed_sweep(
    sweep: Path,
    spec: SweepSpec,
    context: dict,
) -> None:
    def fail_child(*_args):
        raise RuntimeError("deliberate pre-selection failure")

    with pytest.raises(RuntimeError, match="No candidate reached"):
        run_sweep(
            sweep,
            spec,
            run_child=fail_child,
            context_identity=context,
        )


def test_parent_preflight_rejects_dataset_drift_before_resume_scheduling(
    tmp_path,
):
    dataset = tmp_path / "data" / "profiles"
    config = _write_preflight_config(tmp_path, dataset)
    spec = _preflight_spec(config)
    sweep = tmp_path / "sweep"
    context = _runner_context(spec)
    _initialize_failed_sweep(sweep, spec, context)

    parent_lock = json.loads((sweep / "sweep.json").read_text())[
        "context_identity"
    ]["parent_lock"]
    assert parent_lock["dataset"]["portable"] is True
    assert set(parent_lock["dataset"]["split_episode_ids"]) == {
        "train",
        "validation",
        "test",
    }

    demand = dataset / "demand.csv"
    demand.write_bytes(demand.read_bytes() + b"\n")
    calls = []
    with pytest.raises(ValueError, match="changed after verification"):
        run_sweep(
            sweep,
            spec,
            run_child=lambda *_args: calls.append("scheduled"),
            context_identity=_runner_context(spec),
        )
    assert calls == []


def test_parent_source_lock_rejects_helper_function_body_drift(
    tmp_path,
    monkeypatch,
):
    dataset = (
        ROOT / "src" / "sageflex" / "data" / "envs" / "example_device_data"
    )
    module_name = "sweep_function_helper"
    helper = tmp_path / f"{module_name}.py"
    helper.write_text(
        "def research_hook(value):\n    return value + 1\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    config = _write_preflight_config(tmp_path, dataset)
    with config.open("a", encoding="utf-8") as stream:
        stream.write(
            f"from {module_name} import research_hook\n"
            "config['environment_options'] = {'research_hook': research_hook}\n"
        )
    spec = _preflight_spec(config)
    sweep = tmp_path / "sweep"
    first_context = _runner_context(spec)
    _initialize_failed_sweep(sweep, spec, first_context)

    helper.write_text(
        "def research_hook(value):\n    return value + 100\n",
        encoding="utf-8",
    )
    sys.modules.pop(module_name, None)
    second_context = _runner_context(spec)
    assert first_context["parent_lock"] == second_context["parent_lock"]
    assert first_context["source"]["captured_files"] != second_context[
        "source"
    ]["captured_files"]

    calls = []
    with pytest.raises(ValueError, match="Sweep identity changed"):
        run_sweep(
            sweep,
            spec,
            run_child=lambda *_args: calls.append("scheduled"),
            context_identity=second_context,
        )
    assert calls == []


@pytest.mark.parametrize(
    (
        "final_fit_data",
        "expected_splits",
        "expected_validation_fraction",
        "expected_selection_strategy",
        "expected_validation_seeds",
    ),
    (
        (
            "train_only",
            {
                "train": [0, 1, 2, 3, 4],
                "validation": [5],
                "test": [6, 7],
            },
            0.25,
            "validation",
            (11, 23, 47),
        ),
        (
            "train_plus_validation",
            {
                "train": [0, 1, 2, 3, 4, 5],
                "validation": [],
                "test": [6, 7],
            },
            0.0,
            "final",
            (),
        ),
    ),
)
def test_final_adapter_opens_test_only_after_locked_selection(
    tmp_path,
    monkeypatch,
    final_fit_data,
    expected_splits,
    expected_validation_fraction,
    expected_selection_strategy,
    expected_validation_seeds,
):
    sweep = tmp_path / "sweep"
    run = tmp_path / "selection-run"
    base_config = _write_preflight_config(
        tmp_path / "base-checkout",
        ROOT / "src" / "sageflex" / "data" / "envs" / "example_device_data",
    )
    sweep.mkdir()
    run.mkdir()
    overrides = {"learning_rate": 0.001}
    selected_config_path = _write_generated_config(
        sweep,
        base_config,
        overrides,
        3,
        stage="selection",
        candidate_id=None,
    )
    selected_config = resolved_config_document(
        load_config(str(selected_config_path))
    )
    selected_scientific = _identity_config_document(selected_config)
    assert selected_scientific.pop("seed") == 3
    selected_base = dict(selected_scientific)
    selected_base.pop("learning_rate")
    (sweep / "selection.json").write_text(
        json.dumps(
            {
                "locked": True,
                "sweep_id": "sweep-1",
                "validation_objective": "validation/episode_return_mean",
                "direction": "maximize",
                "dataset_fingerprint": "d" * 64,
                "candidate_config_fingerprint": fingerprint_json(
                    selected_scientific
                ),
                "base_config_fingerprint": fingerprint_json(selected_base),
            }
        ),
        encoding="utf-8",
    )
    (sweep / "sweep.json").write_text(
        json.dumps(
            {
                "context_identity": {
                    "source": sweep_runner._source_identity(base_config)
                },
                "spec": {
                    "train_seeds": [3, 7],
                    "final_fit_data": final_fit_data,
                    "parameters": {"learning_rate": {}},
                }
            }
        ),
        encoding="utf-8",
    )
    (sweep / "child_runs.jsonl").write_text(
        json.dumps(
            {
                "candidate_id": "candidate-1",
                "status": "completed",
                "run_directory": str(run),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (run / "dataset.json").write_text(
        json.dumps(
            {
                "dataset": {
                    "content_digest": "c" * 64,
                    "split_episode_ids": {
                        "train": [0, 1, 2, 3, 4],
                        "validation": [5],
                        "test": [6, 7],
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    (run / "resolved_config.json").write_text(
        json.dumps({"schema_version": "1.0.0", "config": selected_config}),
        encoding="utf-8",
    )
    calls = []
    evaluation_module = ModuleType("sageflex.experiments.evaluation")

    def evaluate(run_directory):
        selection = json.loads((sweep / "selection.json").read_text())
        assert selection["locked"] is True
        assert len(final_split_calls) == 2
        calls.append(Path(run_directory))
        return SimpleNamespace(
            aggregate=SimpleNamespace(
                episode_count=2,
                economic_cost_mean=3.5,
            )
        )

    evaluation_module.run_evaluation = evaluate
    monkeypatch.setitem(
        sys.modules,
        "sageflex.experiments.evaluation",
        evaluation_module,
    )
    selected_bundle = SimpleNamespace(
        identity=SimpleNamespace(dataset_fingerprint="d" * 64)
    )
    final_bundle = SimpleNamespace(
        identity=SimpleNamespace(fingerprint="f" * 64)
    )
    monkeypatch.setattr(
        sweep_runner.RunBundle,
        "open",
        lambda _path: selected_bundle,
    )

    final_split_calls = []
    final_configs = []

    def train_final(
        planned,
        *,
        data_path,
        saved_split_episode_ids,
        **_kwargs,
    ):
        config, _, run_directory = planned[0]
        assert data_path == base_config.parent / "data" / "profiles"
        final_configs.append(config)
        final_split_calls.append(saved_split_episode_ids)
        run_directory.mkdir(parents=True, exist_ok=True)
        (run_directory / "dataset.json").write_text(
            json.dumps(
                {
                    "dataset": {
                        "content_digest": "c" * 64,
                        "split_episode_ids": saved_split_episode_ids,
                    }
                }
            ),
            encoding="utf-8",
        )
        return (final_bundle,)

    monkeypatch.setattr(
        sweep_runner,
        "_run_or_resume_training",
        train_final,
    )

    result = SweepFinalEvaluation(str(sweep))(
        str(base_config),
        overrides,
        "candidate-1",
    )

    expected_runs = [
        sweep / "final_runs" / f"final-candidate-1-seed-{seed}"
        for seed in (3, 7)
    ]
    assert result.run_directory == str(expected_runs[0])
    assert calls == expected_runs
    assert final_split_calls == [expected_splits] * 2
    assert [config.selection_strategy for config in final_configs] == [
        expected_selection_strategy,
        expected_selection_strategy,
    ]
    assert [config.validation_seeds for config in final_configs] == [
        expected_validation_seeds,
        expected_validation_seeds,
    ]
    report = json.loads((sweep / "final_evaluations.json").read_text())
    assert report["test_opened_after_selection_lock"] is True
    assert report["final_fit"]["data_policy"] == final_fit_data
    assert report["final_fit"]["validation_fraction"] == expected_validation_fraction
    assert report["final_fit"]["split_episode_ids"] == final_split_calls[0]
    assert report["aggregate"]["run_count"] == 2
    assert report["runs"][0]["economic_cost_mean"] == 3.5
