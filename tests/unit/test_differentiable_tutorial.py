"""Documentation contract for the executable differentiable HEMS tutorial."""

import json
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
TUTORIAL_PATH = REPOSITORY_ROOT / "docs/tutorials/07_differentiable_hems.ipynb"


def test_differentiable_tutorial_uses_the_public_environment_gradient() -> None:
    notebook = json.loads(TUTORIAL_PATH.read_text(encoding="utf-8"))
    source = "\n".join(
        "".join(cell["source"]) for cell in notebook["cells"]
    )

    assert "jax.jacrev(rollout_outputs)" in source
    assert "step_from_requested_power" in source
    assert "jax.value_and_grad(objective" in source
    assert "raw signed margin" in source
    assert "not runtime allowlists" in source
    assert "SAGEFLEX_TUTORIAL_MODE" in source
    assert "must be exactly 'full' or 'ci'" in source
    assert "from tests" not in source
    assert "DifferentiableHEMSLearner" not in source
