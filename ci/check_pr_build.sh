#!/usr/bin/env bash
set -euo pipefail

# Local preflight uses the same commands as the separately named CI steps.
# Reserve the full suite for changes that need broad numerical coverage.
run_full_suite=false
case "$*" in
  "") ;;
  --full) run_full_suite=true ;;
  -h|--help)
    echo "Usage: bash ci/check_pr_build.sh [--full]"
    echo "Default: verified data, platform compatibility tests, and two CPU training smokes."
    echo "--full: run all non-benchmark unit tests instead of the compatibility subset."
    exit 0
    ;;
  *)
    echo "Usage: bash ci/check_pr_build.sh [--full]" >&2
    exit 2
    ;;
esac

sageflex_preflight_tmp_root="${TMPDIR:-${TEMP:-/tmp}}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${sageflex_preflight_tmp_root%/}/sageflex-uv-cache}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${sageflex_preflight_tmp_root%/}/sageflex-cache}"
export JAX_PLATFORMS="${JAX_PLATFORMS:-cpu}"

uv run python ci/prepare_verified_data.py \
  tests/configs/hems/ippo_smoke_2node.py \
  tests/configs/hems/prdl_ippo_smoke_2node.py
if [[ "$run_full_suite" == true ]]; then
  bash ci/tests.sh
else
  bash ci/check_platform.sh
fi
uv run sageflex train tests/configs/hems/ippo_smoke_2node.py
uv run sageflex train tests/configs/hems/prdl_ippo_smoke_2node.py
