#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"

export SAGEFLEX_TUTORIAL_MODE=ci
mkdir -p "$REPO_ROOT/results"
NOTEBOOK_OUTPUT_ROOT="$(mktemp -d "$REPO_ROOT/results/nb.XXXXXXXX")"
trap 'rm -rf -- "$NOTEBOOK_OUTPUT_ROOT"' EXIT
export SAGEFLEX_TUTORIAL_OUTPUT_ROOT="$NOTEBOOK_OUTPUT_ROOT"

uv run --with nbmake pytest --nbmake "$REPO_ROOT/docs/tutorials/" -v --nbmake-timeout=1800
uv run --group docs python "$REPO_ROOT/ci/check_notebook_outputs.py"
