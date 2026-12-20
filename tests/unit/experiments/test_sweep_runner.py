"""Tests for the official sweep-to-run lifecycle adapter."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest

from sageflex.algorithm_tools import sweeps as sweep_runner
from sageflex.algorithm_tools.artifacts import (
    MetricRecord,
    _identity_config_document,
    append_metric,
    fingerprint_json,
)
from sageflex.algorithm_tools.provenance import resolved_config_document
from sageflex.algorithm_tools.sweeps import (
    _write_generated_config,
)
from sageflex.algorithm_tools.sweeps import Grid, SweepSpec, run_sweep
from sageflex.algorithm_tools.configuration import load_config


ROOT = Path(__file__).resolve().parents[3]
BASE_CONFIG = ROOT / "tests/configs/hems/ippo_sweep.py"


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
                f"RATE = {rate!r}\n",
                encoding="utf-8",
            )
            source = project / "sweep.py"
            source.write_text(
                "from sageflex.algorithm_tools.sweeps import Grid, SweepSpec\n"
                "from sweep_parameters import RATE\n"
                f"sweep = SweepSpec(base_config_path={str(BASE_CONFIG)!r}, "
                "parameters={'learning_rate': Grid((RATE,))}, "
                "train_seeds=(3,), seed_aggregation='mean', "
                "candidate_count=1, sampler_seed=17, "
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
    tmp_path,
    verified_profile_data,
    num_parallel_seeds,
):
    seeds = (3,) if num_parallel_seeds == 1 else (3, 7, 11)
    base_config = _write_preflight_config(tmp_path, verified_profile_data)
    base_config.write_text(
        base_config.read_text(encoding="utf-8")
        + "\nconfig.update(hours=1, num_parallel_envs=2, "
        "steps_per_environment_per_update=4, training_updates=2, "
        "updates_per_chunk=1, hidden_dims=(4, 4), ppo_epochs=1, "
        "validation_seeds=(11,), tracking_mode='disabled')\n",
        encoding="utf-8",
    )
    sweep_file = tmp_path / "sweep.py"
    sweep_file.write_text(
        "from sageflex.algorithm_tools.sweeps import Choice, SweepSpec\n"
        f"sweep = SweepSpec(base_config_path={base_config.name!r}, "
        "parameters={'learning_rate': Choice((0.001,))}, "
        f"train_seeds={seeds!r}, num_parallel_seeds={num_parallel_seeds}, "
        "seed_aggregation='mean', "
        "candidate_count=2, sampler_seed=19, execution='sequential')\n",
        encoding="utf-8",
    )
    output = tmp_path / "sweep-output"
    sweep_runner.run_sweep_file(
        sweep_file,
        output_directory=output,
        final_evaluation=False,
    )

    report = json.loads((output / "compilation_groups.json").read_text())
    assert len(report["run_identities"]) == len(seeds)
    assert len(report["groups"]) == 1
    group = next(iter(report["groups"].values()))
    assert group["run_count"] == len(seeds)
    assert len(group["compile_seconds"]) == len(group["steady_seconds"]) == len(seeds)


def test_sweep_stays_in_the_project_that_owns_its_base_config(tmp_path):
    from sageflex import sweep

    project = tmp_path / "study"
    nested = project / "results/runs/other"
    for root in (project, nested):
        (root / "conf/sweeps").mkdir(parents=True)
        (root / "pyproject.toml").write_text("[tool.sageflex]\n")
        (root / "conf/base.py").write_bytes(BASE_CONFIG.read_bytes())
    spec = project / "conf/sweeps/grid.py"
    (project / "conf/__init__.py").touch()
    (spec.parent / "__init__.py").touch()
    (spec.parent / "conf.py").write_text("# Must not shadow the project's conf package.\n")
    (spec.parent / "rates.py").write_text("RATE = 0.001\n")
    spec.write_text(
        "from conf.sweeps.rates import RATE\n"
        "from sageflex.algorithm_tools.sweeps import Grid, SweepSpec\n"
        "sweep = SweepSpec(base_config_path='../base.py', parameters={'learning_rate': Grid((RATE,))}, "
        "train_seeds=(3,), seed_aggregation='mean', candidate_count=1, sampler_seed=17, execution='sequential')\n"
    )
    for output in (nested / "results/runs/search", tmp_path / "external"):
        with pytest.raises(ValueError, match="same project"):
            sweep(spec, output_directory=output)
        assert not output.exists()
    spec.write_text(spec.read_text().replace("../base.py", "../../results/runs/other/conf/base.py"))
    with pytest.raises(ValueError, match="same project"):
        sweep(spec)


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
        "from sageflex.envs.hems import HEMS\n\nclass ProjectHEMS(HEMS):\n    pass\n",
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
        "from sageflex.algorithms.ippo import TrainingConfig as IPPOConfig, learn\n\n"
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
        "    learn=learn,\n"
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

    assert (
        load_config(str(path)).profile_assignments["assignment"]["agents"] == "unique"
    )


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
                    "hidden_dims": (16, 16),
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


def test_official_two_seed_sweep_normalizes_only_the_training_seed(
    tmp_path,
    monkeypatch,
):
    sweep = tmp_path / "sweep"
    base_config = _write_preflight_config(
        tmp_path / "base-checkout",
        ROOT / "src" / "sageflex" / "examples" / "datasets" / "example_device",
    )
    spec = SweepSpec(
        base_config_path=str(base_config),
        parameters={"learning_rate": Grid((0.001,))},
        train_seeds=(3, 7),
        constraint_mode="soft",
        feasibility_tolerance=None,
        seed_aggregation="mean",
        candidate_count=1,
        sampler_seed=0,
        execution="sequential",
        compilation_signature="hems-a1-t96",
    )

    bundles = {}

    def materialize_run(configs, *, output_directories, data_path, **_kwargs):
        config, run_directory = configs[0], output_directories[0]
        assert data_path == base_config.parent / "data" / "profiles"
        run_directory.mkdir(parents=True)
        document = resolved_config_document(config)
        (run_directory / "resolved_config.json").write_text(
            json.dumps({"schema_version": "1.0.0", "config": document}),
            encoding="utf-8",
        )
        (run_directory / "metadata.json").write_text("{}", encoding="utf-8")
        (run_directory / "selection.json").write_text(
            json.dumps({"score": 1.0, "normalized_constraint_violation": 0.0})
        )
        config_fingerprint = fingerprint_json(_identity_config_document(document))
        bundles[run_directory] = SimpleNamespace(
            identity=SimpleNamespace(
                fingerprint=fingerprint_json(
                    {"config_fingerprint": config_fingerprint}
                ),
                dataset_fingerprint="d" * 64,
                config_fingerprint=config_fingerprint,
            )
        )

    from sageflex.algorithm_tools import training

    monkeypatch.setattr(
        training,
        "run_seed_training",
        materialize_run,
    )
    monkeypatch.setattr(sweep_runner.RunBundle, "open", lambda path: bundles[path])
    monkeypatch.setattr(sweep_runner, "_compilation_signature", lambda _: "hems-a1-t96")
    monkeypatch.setattr(sweep_runner, "_write_compilation_report", lambda _: None)
    run_sweep(sweep, spec, final_evaluation=False)

    children = [
        json.loads(line)
        for line in (sweep / "child_runs.jsonl").read_text().splitlines()
    ]
    candidate = json.loads((sweep / "candidates.jsonl").read_text())
    selection = json.loads((sweep / "selection.json").read_text())
    assert len({child["config_fingerprint"] for child in children}) == 2
    assert len({child["candidate_config_fingerprint"] for child in children}) == 1
    assert (
        candidate["candidate_config_fingerprint"]
        == children[0]["candidate_config_fingerprint"]
    )
    assert (
        selection["candidate_config_fingerprint"]
        == candidate["candidate_config_fingerprint"]
    )
    assert len({child["base_config_fingerprint"] for child in children}) == 1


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
                "config['hidden_dims'] = (HIDDEN_DIM, HIDDEN_DIM)",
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
    dataset = ROOT / "src" / "sageflex" / "examples" / "datasets" / "example_device"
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
    source = {}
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
                "candidate_config_fingerprint": fingerprint_json(selected_scientific),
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
        ROOT / "src" / "sageflex" / "examples" / "datasets" / "example_device",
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
    selected_config = resolved_config_document(load_config(str(selected_config_path)))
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
                "candidate_config_fingerprint": fingerprint_json(selected_scientific),
                "base_config_fingerprint": fingerprint_json(selected_base),
            }
        ),
        encoding="utf-8",
    )
    (sweep / "sweep.json").write_text(
        json.dumps(
            {
                "context_identity": {"source": {}},
                "spec": {
                    "train_seeds": [3, 7],
                    "final_fit_data": final_fit_data,
                    "parameters": {"learning_rate": {}},
                },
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
    evaluation_module = ModuleType("sageflex.evaluation.runs")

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
        "sageflex.evaluation.runs",
        evaluation_module,
    )
    selected_bundle = SimpleNamespace(
        identity=SimpleNamespace(dataset_fingerprint="d" * 64)
    )
    final_bundle = SimpleNamespace(identity=SimpleNamespace(fingerprint="f" * 64))
    monkeypatch.setattr(
        sweep_runner.RunBundle,
        "open",
        lambda path: (
            final_bundle if path.parent.name == "final_runs" else selected_bundle
        ),
    )

    final_split_calls = []
    final_configs = []

    def train_final(
        configs,
        *,
        output_directories,
        data_path,
        saved_split_episode_ids,
        **_kwargs,
    ):
        config, run_directory = configs[0], output_directories[0]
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

    from sageflex.algorithm_tools import training

    monkeypatch.setattr(
        training,
        "run_seed_training",
        train_final,
    )

    spec = SweepSpec(
        base_config_path=str(base_config),
        parameters={"learning_rate": Grid((0.001,))},
        train_seeds=(3, 7),
        seed_aggregation="mean",
        candidate_count=1,
        sampler_seed=0,
        execution="sequential",
        final_fit_data=final_fit_data,
        constraint_mode="soft",
    )
    result = sweep_runner._fit_and_evaluate(
        sweep,
        spec,
        {
            "candidate_id": "candidate-1",
            "overrides": overrides,
            "sweep_id": "sweep-1",
        },
    )

    expected_runs = [
        sweep / "final_runs" / f"final-candidate-1-seed-{seed}" for seed in (3, 7)
    ]
    assert result == expected_runs[0]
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
