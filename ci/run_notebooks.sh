#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"

uv run --with nbmake pytest --nbmake "$REPO_ROOT/docs/tutorials/" -v --nbmake-timeout=1800
