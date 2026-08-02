"""Keep expensive tutorials explicit and reduced only in notebook CI."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CUSTOMIZATION_TUTORIAL = ROOT / "docs/tutorials/06_training_tutorial_3.ipynb"
NOTEBOOK_SCRIPT = ROOT / "ci/run_notebooks.sh"


def test_customization_tutorial_keeps_full_gpu_and_reduced_ci_budgets() -> None:
    notebook = json.loads(CUSTOMIZATION_TUTORIAL.read_text(encoding="utf-8"))
    source = "\n".join(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    )

    assert 'TUTORIAL_MODE == "full"' in source
    assert "TRAIN_BATCH_SIZE = 1024" in source
    assert "TRAIN_UPDATES = 500" in source
    assert 'TUTORIAL_MODE == "ci"' in source
    assert "TRAIN_BATCH_SIZE = 2" in source
    assert "TRAIN_UPDATES = 1" in source
    assert "must be exactly 'full' or 'ci'" in source


def test_notebook_ci_selects_local_reduced_execution() -> None:
    script = NOTEBOOK_SCRIPT.read_text(encoding="utf-8")

    assert "SAGEFLEX_TUTORIAL_MODE=ci" in script
    assert "SAGEFLEX_TUTORIAL_TRACKING=disabled" in script
    assert "SAGEFLEX_TUTORIAL_OUTPUT_ROOT" in script
    assert "mktemp -d" in script
