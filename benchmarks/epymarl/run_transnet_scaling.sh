#!/usr/bin/env bash
# CS1 transmission scaling under the current complete-episode protocol.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

exec "${SAGEFLEX_BENCH_PYTHON:-${REPO_ROOT}/.venv/bin/python}" \
  -m benchmarks.case_study_1.run "$@"
