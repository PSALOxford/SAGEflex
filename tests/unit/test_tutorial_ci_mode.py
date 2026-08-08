"""Keep notebook CI execution local and reduced."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK_SCRIPT = ROOT / "ci/run_notebooks.sh"


def test_notebook_ci_selects_local_reduced_execution() -> None:
    script = NOTEBOOK_SCRIPT.read_text(encoding="utf-8")

    assert "SAGEFLEX_TUTORIAL_MODE=ci" in script
    assert "SAGEFLEX_TUTORIAL_TRACKING=disabled" in script
    assert "SAGEFLEX_TUTORIAL_OUTPUT_ROOT" in script
    assert "mktemp -d" in script
