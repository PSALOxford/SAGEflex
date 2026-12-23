#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
HTML_OUTPUT="$REPO_ROOT/docs/_build/html"

# The output is generated content. Removing this exact directory prevents
# deleted pages (for example retired AutoAPI trees) surviving in previews.
rm -rf -- "$HTML_OUTPUT"

uv run --group docs sphinx-build -W --keep-going -E -a \
    -d "$REPO_ROOT/docs/_build/doctrees" \
    "$REPO_ROOT/docs" \
    "$HTML_OUTPUT"
uv run python "$REPO_ROOT/ci/check_docs_links.py" "$HTML_OUTPUT"
