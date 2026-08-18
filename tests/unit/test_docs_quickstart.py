"""Keep the landing-page Python quickstart short and executable."""

import runpy
from pathlib import Path
from types import SimpleNamespace

import sageflex
import sageflex.viz


ROOT = Path(__file__).resolve().parents[2]
QUICKSTART = ROOT / "docs" / "quickstart.py"


def test_python_quickstart_uses_the_public_training_api(monkeypatch):
    calls = []
    config = object()

    def load_config(path):
        calls.append(path)
        return config

    monkeypatch.setattr(sageflex, "load_config", load_config)

    def train(value):
        calls.append(value)
        return SimpleNamespace(run_directory="runs/example")

    monkeypatch.setattr(sageflex, "train", train)
    monkeypatch.setattr(sageflex, "evaluate", calls.append)
    monkeypatch.setattr(sageflex.viz, "plot_run_costs", calls.append)
    monkeypatch.setattr(sageflex, "plot_dispatch", calls.append)

    runpy.run_path(str(QUICKSTART), run_name="__main__")

    assert calls == [
        "conf/hems/ippo_quickstart.py",
        config,
        "runs/example",
        "runs/example",
        "runs/example",
    ]
    assert len(QUICKSTART.read_text().splitlines()) <= 10
