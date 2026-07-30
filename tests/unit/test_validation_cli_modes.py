"""The normal runners intentionally expose only the strict config data path."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

import pytest


SMOKE_CONFIG = Path("conf/ippo_hems_smoke_2node.py").resolve()
TRAIN_SCRIPT = Path("src/train.py").resolve()
TEST_SCRIPT = Path("src/test.py").resolve()


def _run_script(script: Path, argv: list[str]) -> None:
    old_argv = sys.argv[:]
    sys.argv = argv
    try:
        runpy.run_path(str(script), run_name="__main__")
    finally:
        sys.argv = old_argv


@pytest.mark.parametrize(
    ("script", "obsolete_flag"),
    [
        (TRAIN_SCRIPT, "--data-path"),
        (TRAIN_SCRIPT, "--validation"),
        (TRAIN_SCRIPT, "--episode-provider"),
        (TEST_SCRIPT, "--data-path"),
        (TEST_SCRIPT, "--validation"),
        (TEST_SCRIPT, "--episode-provider"),
    ],
)
def test_runners_reject_obsolete_data_flags(script: Path, obsolete_flag: str):
    with pytest.raises(SystemExit) as exc_info:
        _run_script(
            script,
            [
                script.name,
                "--config",
                str(SMOKE_CONFIG),
                obsolete_flag,
                "unused",
            ],
        )

    assert exc_info.value.code == 2
