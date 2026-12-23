#!/usr/bin/env bash
set -euo pipefail

uv run pytest -q --ignore=tests/benchmarks "$@"
