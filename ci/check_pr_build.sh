#!/usr/bin/env bash
set -euo pipefail

# Keep this as the single command shared by local preflight and the
# cross-platform GitHub build matrix.
sageflex_preflight_tmp_root="${TMPDIR:-${TEMP:-/tmp}}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${sageflex_preflight_tmp_root%/}/sageflex-uv-cache}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${sageflex_preflight_tmp_root%/}/sageflex-cache}"
export JAX_PLATFORMS="${JAX_PLATFORMS:-cpu}"

uv run python ci/prepare_verified_data.py \
  conf/hems/ippo_smoke_2node.py \
  conf/hems/prdl_ippo_smoke_2node.py
bash ci/tests.sh
uv run sageflex train conf/hems/ippo_smoke_2node.py
uv run sageflex train conf/hems/prdl_ippo_smoke_2node.py
