#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$REPO_ROOT"

export JAX_PLATFORMS=cpu
export SAGEFLEX_TUTORIAL_TRACKING=disabled
export MPLCONFIGDIR="${XDG_CACHE_HOME:-$REPO_ROOT/.cache}/matplotlib"

# Exercise the exact account-free CLI path documented for a clean checkout.
# Keep one reusable canonical HEMS package. Short smoke configurations slice
# complete one-hour episodes from this longer 24-hour source timeline.
printf '24\n15\n8\nno\n' | uv run sageflex init-data \
    --config conf/hems/ippo_smoke_2node.py
uv run sageflex verify-data data/hems \
    --config conf/hems/ippo_smoke_2node.py

training_output="$(uv run sageflex train conf/hems/ippo_smoke_2node.py)"
printf '%s\n' "$training_output"
run_directory="$(
    printf '%s\n' "$training_output" \
        | sed -n 's/^Run bundle: //p' \
        | tail -n 1
)"
if [[ -z "$run_directory" || ! -d "$run_directory" ]]; then
    echo "Quickstart training did not publish a run directory." >&2
    exit 1
fi

uv run sageflex evaluate "$run_directory" \
    --seeds 1001 \
    --max-episodes 1
uv run sageflex plot-dispatch "$run_directory" \
    --seed 1001 \
    --episode 0

uv run sageflex --help >/dev/null
for command in init-data verify-data train evaluate plot-dispatch sweep sync; do
    uv run sageflex "$command" --help >/dev/null
done

# Exercise the separately documented public Python workflow against the same
# verified package. This is intentionally a real run, not an import-only check.
uv run python docs/quickstart_api.py
