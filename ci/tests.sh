#!/usr/bin/env bash
set -euo pipefail

uv run pytest -vv --cov --cov-report=term-missing --cov-report=html
