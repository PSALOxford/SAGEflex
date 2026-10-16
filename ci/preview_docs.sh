#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"

PORT="${PORT:-8080}"

if [[ ! -d "$REPO_ROOT/docs/_build/html" ]]; then
    echo "No build found — running initial build..."
    bash "$SCRIPT_DIR/build_docs.sh"
fi

echo "Serving docs at http://localhost:${PORT} — press Ctrl+C to stop"
echo "Run ./ci/build_docs.sh in another terminal to rebuild"
uv run --group docs python -m http.server "$PORT" --bind 0.0.0.0 --directory "$REPO_ROOT/docs/_build/html"
