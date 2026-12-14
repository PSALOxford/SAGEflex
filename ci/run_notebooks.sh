#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"

export SAGEFLEX_TUTORIAL_MODE=ci
export SAGEFLEX_TUTORIAL_TRACKING=disabled
# Never resume a notebook sweep created from a different source identity.
NOTEBOOK_OUTPUT_ROOT="$(mktemp -d)"
trap 'rm -rf -- "$NOTEBOOK_OUTPUT_ROOT"' EXIT
export SAGEFLEX_TUTORIAL_OUTPUT_ROOT="$NOTEBOOK_OUTPUT_ROOT"

uv run --extra power-flow --with nbmake pytest --nbmake "$REPO_ROOT/docs/tutorials/" "$REPO_ROOT/docs/how-to/" -v --nbmake-timeout=1800
uv run --group docs python "$REPO_ROOT/ci/check_notebook_outputs.py"
