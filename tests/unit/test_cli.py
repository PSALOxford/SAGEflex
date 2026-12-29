"""Tests for the lightweight installable command-line entry."""

from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path
from types import ModuleType


import pytest

import sageflex
from sageflex import cli


ROOT = Path(__file__).resolve().parents[2]


def _module(name: str, **attributes: object) -> ModuleType:
    module = ModuleType(name)
    for attribute, value in attributes.items():
        setattr(module, attribute, value)
    return module


def test_help_does_not_import_numerical_dependencies():
    code = """
import sys
from sageflex.cli import main
try:
    main(["--help"])
except SystemExit as error:
    assert error.code == 0
forbidden = ("jax", "grain", "pandas", "scipy", "matplotlib")
loaded = sorted(name for name in forbidden if name in sys.modules)
assert not loaded, loaded
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "sageflex train" not in result.stderr
    assert (
        "{init,download,verify-data,train,evaluate,plot-dispatch,sweep}"
        in result.stdout
    )


def test_download_households_checks_archive_and_preserves_local_edits(tmp_path, monkeypatch, capsys):
    import hashlib
    from importlib.metadata import version
    from zipfile import ZipFile

    import numpy as np

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SAGEFLEX_RESOURCES", str(tmp_path))
    archive = tmp_path / f"sageflex-profiles-clnr-data-{version('sageflex')}.zip"
    profiles = np.arange(21 * 48, dtype=np.float32).reshape(21, 1, 48)
    np.save(tmp_path / "demand.npy", profiles)
    with ZipFile(archive, "w") as bundle:
        bundle.write(tmp_path / "demand.npy", "clnr-data/demand.npy")
    checksum = archive.with_suffix(".zip.sha256")
    checksum.write_text("0" * 64)
    target = tmp_path / "data/clnr-data/demand.npy"
    with pytest.raises(ValueError, match="Checksum mismatch"):
        cli.main(["download", "clnr-data"])
    assert not target.exists()

    checksum.write_text(hashlib.sha256(archive.read_bytes()).hexdigest())
    cli.main(["download", "clnr-data"])
    assert "21 CLNR household profiles" in capsys.readouterr().out
    np.testing.assert_array_equal(np.load(target), profiles)
    np.save(target, profiles[:2])
    cli.main(["download", "clnr-data"])
    np.testing.assert_array_equal(np.load(target), profiles[:2])


def test_init_creates_independent_demo_outside_the_checkout(tmp_path, monkeypatch):
    from sageflex.algorithm_tools.sweeps import load_sweep_spec

    project = tmp_path / "EV charging"
    cli.main(["init", str(project), "--demo", "ev_charging"])
    monkeypatch.chdir(project / "scripts")
    for name in ("networks", "visualisation", "results/runs", "results/anchor"):
        assert (project / name).is_dir()
    assert not (project / "tutorials").exists()
    spec = load_sweep_spec(project / "conf/sweeps/maddpg.py")
    charging = sageflex.load_config(spec.base_config_path)
    assert charging.environment.__name__ == "ChargingEnv"
    assert charging.algorithm.name == "tutorial_maddpg"
    assert (project / charging.data_path / "verification.json").is_file()


def test_init_includes_paper_timings_used_by_the_plot_notebook(tmp_path):
    import csv
    import json

    project = tmp_path / "power-flow"
    cli.main(["init", str(project), "--demo", "case_study_2"])
    anchor = project / "results/anchor"
    assert json.loads((anchor / "metadata.json").read_text())["source_commit"]
    with (anchor / "forward.csv").open() as stream:
        published = {
            (row["network"], int(row["batch"]), row["method"]): float(row["ms_per_instance"])
            for row in csv.DictReader(stream) if row["ms_per_instance"]
        }
    rows = json.loads((anchor / "comparison.json").read_text())["rows"]
    plotted = {
        (row["network"], row["batch_size"], row["option"]): 1000 * row["seconds"] / row["batch_size"]
        for row in rows if row["seconds"] is not None
    }
    assert plotted == pytest.approx(published)


def test_nested_project_resolves_its_own_config_modules_and_data(tmp_path, monkeypatch):
    from sageflex.algorithm_tools.configuration import config_source
    from sageflex.algorithm_tools.provenance import resolved_config_document
    from sageflex.data.profile_manifest import resolve_config_data_path

    parent = tmp_path / "study"
    nested = parent / "studies" / "custom"
    cli.main(["init", str(parent)])
    cli.main(["init", str(nested)])
    monkeypatch.chdir(parent)
    for root, profile in ((parent, "outer"), (nested, "inner")):
        (root / "envs/settings.py").write_text(f"PROFILE = {profile!r}\n", encoding="utf-8")
        (root / "conf/envs.py").write_text("# Must not shadow the project's envs package.\n")
        (root / "conf/settings.py").write_text("from envs.settings import PROFILE\n")
        (root / "conf/train.py").write_text(
            "from conf.settings import PROFILE\n"
            "from sageflex.algorithms.ippo import IPPO\n"
            "from sageflex.envs import HEMS\n"
            "config = dict(algorithm=IPPO, environment=HEMS, hidden_dims=(8,), data_path=PROFILE)\n",
            encoding="utf-8",
        )
    for root, profile in ((nested, "inner"), (parent, "outer")):
        path = root / "conf/train.py"
        config = sageflex.load_config(path)
        assert config.data_path == profile
        assert resolve_config_data_path(config.data_path, config_path=path) == root / "data" / profile
        assert not (root / "tutorials").exists()

        saved = root / "results/runs/saved"
        saved.mkdir()
        (saved / "config.py").write_text(config_source(config, resolved_config_document(config)))
        (root / "envs/settings.py").write_text("PROFILE = 'changed'\n")
        replay = sageflex.load_config(saved / "config.py")
        assert replay.data_path == profile


def test_init_preserves_existing_project_files(tmp_path):
    notes = tmp_path / "README.md"
    notes.write_text("Experiment notes", encoding="utf-8")
    with pytest.raises(FileExistsError):
        cli.main(["init", str(tmp_path)])
    assert notes.read_text(encoding="utf-8") == "Experiment notes"


def test_project_installs_the_sageflex_command():
    with (ROOT / "pyproject.toml").open("rb") as file:
        project = tomllib.load(file)["project"]

    assert project["scripts"] == {"sageflex": "sageflex.cli:main"}


def test_train_command_loads_config_and_calls_shared_runner(monkeypatch):
    config = object()
    calls = []
    monkeypatch.setitem(
        sys.modules,
        "sageflex.algorithm_tools.configuration",
        _module("sageflex.algorithm_tools.configuration", load_config=lambda path: config),
    )
    monkeypatch.setitem(
        sys.modules,
        "sageflex.algorithm_tools.training",
        _module(
            "sageflex.algorithm_tools.training",
            run_training=lambda value, **kwargs: calls.append((value, kwargs)),
        ),
    )

    cli.main(["train", "conf/example.py"])

    assert calls == [
        (
            config,
            {"config_path": "conf/example.py", "resume_from": None, "resume_options": {}},
        )
    ]
    cli.main([
        "train", "--resume", "runs/example",
        "--resume-option", "log_each_update=true",
        "--resume-option", "evaluation_batch_size=2",
        "--resume-option", 'data_storage="memory"',
    ])
    assert calls[-1] == (None, {
        "config_path": None, "resume_from": "runs/example",
        "resume_options": {
            "log_each_update": True, "evaluation_batch_size": 2,
            "data_storage": "memory",
        },
    })


def test_evaluate_command_forwards_public_options(monkeypatch):
    calls = []
    monkeypatch.setitem(
        sys.modules,
        "sageflex.evaluation.runs",
        _module(
            "sageflex.evaluation.runs",
            run_evaluation=lambda value, **kwargs: calls.append((value, kwargs)),
        ),
    )

    cli.main(
        [
            "evaluate",
            "runs/example",
            "--data-path", "winter",
            "--seeds",
            "3",
            "7",
            "--mode",
            "chronological_carry",
            "--max-episodes",
            "2",
            "--stochastic",
            "--strict-source",
        ]
    )

    assert calls == [
        (
            "runs/example",
            {
                "evaluation_seeds": [3, 7],
                "mode": "chronological_carry",
                "deterministic": False,
                "max_episodes": 2,
                "strict_source": True,
                "data_path": "winter",
            },
        )
    ]


def test_plot_dispatch_command_forwards_public_options(monkeypatch):
    calls = []
    monkeypatch.setitem(
        sys.modules,
        "sageflex.evaluation.runs",
        _module(
            "sageflex.evaluation.runs",
            plot_dispatch=lambda value, **kwargs: calls.append((value, kwargs)),
        ),
    )

    cli.main(
        [
            "plot-dispatch",
            "runs/example",
            "--seed",
            "1001",
            "--episode",
            "1",
            "--output",
            "figures/dispatch.png",
            "--data-path",
            "/datasets/example",
        ]
    )

    assert calls == [
        (
            "runs/example",
            {
                "evaluation_seed": 1001,
                "episode_index": 1,
                "output_path": "figures/dispatch.png",
                "data_path": "/datasets/example",
                "agents": None,
            },
        )
    ]


def test_sweep_command_calls_the_standard_experiment_adapter(monkeypatch, tmp_path):
    (tmp_path / "pyproject.toml").write_text("[tool.sageflex]\n")
    spec = tmp_path / "conf/sweep.py"
    calls = []
    monkeypatch.setitem(
        sys.modules,
        "sageflex.algorithm_tools.sweeps",
        _module(
            "sageflex.algorithm_tools.sweeps",
            run_sweep_file=lambda value, **kwargs: calls.append((value, kwargs)),
        ),
    )

    cli.main(
        [
            "sweep",
            str(spec),
            "--name",
            "example",
            "--no-final-evaluation",
        ]
    )

    assert calls == [
        (
            str(spec),
            {
                "output_directory": tmp_path / "results/runs/example",
                "final_evaluation": False, "test_data_path": None,
            },
        )
    ]
    cli.main(["sweep", str(spec), "--test-data-path", "winter"])
    assert calls[-1] == (
        str(spec),
        {"output_directory": None, "final_evaluation": True, "test_data_path": "winter"},
    )
    with pytest.raises(SystemExit) as error:
        cli.main(["sweep", str(spec), "--name", "../other"])
    assert error.value.code == 2


def test_public_python_entrypoints_are_lazy(monkeypatch):
    config = object()
    calls = []
    monkeypatch.setitem(
        sys.modules,
        "sageflex.algorithm_tools.training",
        _module(
            "sageflex.algorithm_tools.training",
            run_training=lambda value, **kwargs: calls.append(
                ("train", value, kwargs)
            ),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "sageflex.algorithm_tools.sweeps",
        _module(
            "sageflex.algorithm_tools.sweeps",
            run_sweep_file=lambda value, **kwargs: calls.append(
                ("sweep", value, kwargs)
            ),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "sageflex.evaluation.runs",
        _module(
            "sageflex.evaluation.runs",
            run_evaluation=lambda value, **kwargs: calls.append(
                ("evaluate", value, kwargs)
            ),
            plot_dispatch=lambda value, **kwargs: calls.append(
                ("plot_dispatch", value, kwargs)
            ),
        ),
    )

    sageflex.train(config)
    sageflex.evaluate(
        "runs/example",
        data_path="winter", evaluation_seeds=(4,),
        max_episodes=2,
    )
    sageflex.plot_dispatch("runs/example", evaluation_seed=4, episode_index=1)
    sageflex.sweep("conf/sweep.py", test_data_path="winter", output_directory="sweeps/example")

    assert calls == [
        (
            "train",
            config,
            {"config_path": None, "resume_from": None, "resume_options": None},
        ),
        (
            "evaluate",
            "runs/example",
            {
                "evaluation_seeds": (4,),
                "mode": "independent",
                "deterministic": True,
                "nominal_reset": False,
                "strict_source": False,
                "max_episodes": 2,
                "data_path": "winter",
            },
        ),
        (
            "plot_dispatch",
            "runs/example",
            {
                "evaluation_seed": 4,
                "episode_index": 1,
                "output_path": None,
                "data_path": None,
            },
        ),
        (
            "sweep",
            "conf/sweep.py",
            {
                "output_directory": "sweeps/example",
                "final_evaluation": True, "test_data_path": "winter",
            },
        ),
    ]
