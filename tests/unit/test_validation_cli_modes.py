"""Real CLI smoke tests for validation mode selection in train/test entrypoints."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

import pandas as pd
import pytest
import shutil


SMOKE_CONFIG = Path("conf/ippo_hems_smoke_2node.py").resolve()
SMOKE_DATASET = Path("src/sageflex/data/envs/example_2_nodes_csv").resolve()
TRAIN_SCRIPT = Path("src/train.py").resolve()
TEST_SCRIPT = Path("src/test.py").resolve()


def _copy_smoke_dataset(tmp_path: Path) -> Path:
    dataset = tmp_path / "example_2_nodes_csv"
    shutil.copytree(SMOKE_DATASET, dataset)

    for csv_name in (
        "import_price.csv",
        "export_price.csv",
        "demand.csv",
        "solar.csv",
        "temperature.csv",
    ):
        csv_path = dataset / csv_name
        df = pd.read_csv(csv_path)
        df["time_idx"] = df["time_idx"].astype(str)
        df.to_csv(csv_path, index=False)

    return dataset


def _run_script(script: Path, argv: list[str]) -> None:
    old_argv = sys.argv[:]
    sys.argv = argv
    try:
        runpy.run_path(str(script), run_name="__main__")
    finally:
        sys.argv = old_argv


def test_train_defaults_to_basic_validation(tmp_path: Path):
    dataset = _copy_smoke_dataset(tmp_path)
    artifacts_dir = tmp_path / "missing_artifacts"

    with pytest.raises(Exception) as excinfo:
        _run_script(
            TRAIN_SCRIPT,
            [
                "train.py",
                "--config",
                str(SMOKE_CONFIG),
                "--data-path",
                str(dataset),
                "--episode-provider",
                "grain",
                "--artifacts-dir",
                str(artifacts_dir),
            ],
        )

    message = str(excinfo.value)
    assert "Schema error" not in message
    assert "Validation failed" not in message


def test_test_defaults_to_basic_validation(tmp_path: Path):
    dataset = _copy_smoke_dataset(tmp_path)
    missing_model = tmp_path / "missing.msgpack"

    with pytest.raises(Exception) as excinfo:
        _run_script(
            TEST_SCRIPT,
            [
                "test.py",
                "--config",
                str(SMOKE_CONFIG),
                "--data-path",
                str(dataset),
                "--model",
                str(missing_model),
            ],
        )

    message = str(excinfo.value)
    assert "Schema error" not in message
    assert "Validation failed" not in message
