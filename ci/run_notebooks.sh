#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"

# The HEMS sweep uses eight days of default profiles. The derivative example
# uses a separate four-step fixture with fixed device trajectories.
uv run python "$REPO_ROOT/ci/prepare_verified_data.py" \
    "$REPO_ROOT/docs/tutorials/examples/ippo_validation_tutorial.py" \
    "$REPO_ROOT/docs/tutorials/examples/differentiability_tutorial.py"

export SAGEFLEX_TUTORIAL_MODE=ci
export SAGEFLEX_TUTORIAL_TRACKING=disabled
# Keep each sweep fresh and inside its project so the saved policy can
# import the guide's custom environment during final evaluation.
mkdir -p "$REPO_ROOT/results"
NOTEBOOK_OUTPUT_ROOT="$(mktemp -d "$REPO_ROOT/results/nb.XXXXXXXX")"
trap 'rm -rf -- "$NOTEBOOK_OUTPUT_ROOT"' EXIT
export SAGEFLEX_TUTORIAL_OUTPUT_ROOT="$NOTEBOOK_OUTPUT_ROOT"
# Leave room for the full evaluation digest on Windows.
export SAGEFLEX_TUTORIAL_SWEEP_DIR="$NOTEBOOK_OUTPUT_ROOT/ippo"

uv run --with nbmake pytest --nbmake "$REPO_ROOT/docs/tutorials/" "$REPO_ROOT/docs/how-to/" -v --nbmake-timeout=1800
uv run --group docs python "$REPO_ROOT/ci/check_notebook_outputs.py"
