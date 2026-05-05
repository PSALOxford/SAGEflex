#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"

uv run --group docs sphinx-build -E "$REPO_ROOT/docs" "$REPO_ROOT/docs/_build/html"
