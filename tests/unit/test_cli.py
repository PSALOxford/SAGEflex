"""Tests for the lightweight installable command-line entry."""

from __future__ import annotations

import runpy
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
    assert "{train,evaluate,sweep,sync}" in result.stdout


def test_project_installs_the_sageflex_command():
    with (ROOT / "pyproject.toml").open("rb") as file:
        project = tomllib.load(file)["project"]

    assert project["scripts"] == {"sageflex": "sageflex.cli:main"}


def test_train_command_loads_config_and_calls_shared_runner(monkeypatch):
    config = object()
    calls = []
    monkeypatch.setitem(
        sys.modules,
        "sageflex.utils.config_loader",
        _module("sageflex.utils.config_loader", load_config=lambda path: config),
    )
    monkeypatch.setitem(
        sys.modules,
        "sageflex.experiments.training",
        _module(
            "sageflex.experiments.training",
            run_training=lambda value, **kwargs: calls.append((value, kwargs)),
        ),
    )

    cli.main(["train", "conf/example.py"])

    assert calls == [
        (
            config,
            {"config_path": "conf/example.py", "resume_from": None},
        )
    ]


def test_evaluate_command_forwards_public_options(monkeypatch):
    calls = []
    monkeypatch.setitem(
        sys.modules,
        "sageflex.experiments.evaluation",
        _module(
            "sageflex.experiments.evaluation",
            run_evaluation=lambda value, **kwargs: calls.append((value, kwargs)),
        ),
    )

    cli.main(
        [
            "evaluate",
            "runs/example",
            "--seeds",
            "3",
            "7",
            "--mode",
            "chronological_carry",
            "--max-episodes",
            "2",
            "--stochastic",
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
                "data_path": None,
            },
        )
    ]


def test_sweep_command_calls_the_standard_experiment_adapter(monkeypatch):
    calls = []
    monkeypatch.setitem(
        sys.modules,
        "sageflex.experiments.sweep_runner",
        _module(
            "sageflex.experiments.sweep_runner",
            run_sweep_file=lambda value, **kwargs: calls.append((value, kwargs)),
        ),
    )

    cli.main(
        [
            "sweep",
            "conf/sweep.py",
            "--output",
            "sweeps/example",
            "--no-final-evaluation",
        ]
    )

    assert calls == [
        (
            "conf/sweep.py",
            {
                "output_directory": "sweeps/example",
                "final_evaluation": False,
            },
        )
    ]


def test_public_python_train_evaluate_and_sweep_are_lazy(monkeypatch):
    config = object()
    calls = []
    monkeypatch.setitem(
        sys.modules,
        "sageflex.experiments.training",
        _module(
            "sageflex.experiments.training",
            run_training=lambda value, **kwargs: calls.append(
                ("train", value, kwargs)
            ),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "sageflex.experiments.sweep_runner",
        _module(
            "sageflex.experiments.sweep_runner",
            run_sweep_file=lambda value, **kwargs: calls.append(
                ("sweep", value, kwargs)
            ),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "sageflex.experiments.evaluation",
        _module(
            "sageflex.experiments.evaluation",
            run_evaluation=lambda value, **kwargs: calls.append(
                ("evaluate", value, kwargs)
            ),
        ),
    )

    sageflex.train(config)
    sageflex.evaluate(
        "runs/example",
        evaluation_seeds=(4,),
        max_episodes=2,
    )
    sageflex.sweep("conf/sweep.py", output_directory="sweeps/example")

    assert calls == [
        (
            "train",
            config,
            {"config_path": None, "resume_from": None},
        ),
        (
            "evaluate",
            "runs/example",
            {
                "evaluation_seeds": (4,),
                "mode": "independent",
                "deterministic": True,
                "max_episodes": 2,
                "data_path": None,
            },
        ),
        (
            "sweep",
            "conf/sweep.py",
            {
                "output_directory": "sweeps/example",
                "final_evaluation": True,
            },
        ),
    ]


@pytest.mark.parametrize(
    ("command", "obsolete_flag"),
    [
        ("train", "--data-path"),
        ("train", "--validation"),
        ("train", "--episode-provider"),
        ("evaluate", "--validation"),
        ("evaluate", "--episode-provider"),
    ],
)
def test_public_commands_reject_obsolete_flags(command: str, obsolete_flag: str):
    with pytest.raises(SystemExit) as exc_info:
        cli.main([command, "conf/example.py", obsolete_flag, "unused"])

    assert exc_info.value.code == 2


@pytest.mark.parametrize(
    ("script_name", "argv", "expected"),
    [
        (
            "train.py",
            ["train.py", "--config", "conf/example.py"],
            ["train", "conf/example.py"],
        ),
        (
            "test.py",
            [
                "test.py",
                "--config",
                "conf/example.py",
                "--model",
                "model.msgpack",
                "--force_random_policy",
            ],
            [
                "evaluate",
                "conf/example.py",
                "--model",
                "model.msgpack",
                "--force-random-policy",
            ],
        ),
    ],
)
def test_legacy_scripts_only_translate_arguments(
    monkeypatch,
    script_name: str,
    argv: list[str],
    expected: list[str],
):
    calls = []
    monkeypatch.setattr(cli, "main", lambda values: calls.append(values))
    monkeypatch.setattr(sys, "argv", argv)

    runpy.run_path(str(ROOT / "src" / script_name), run_name="__main__")

    assert calls == [expected]
