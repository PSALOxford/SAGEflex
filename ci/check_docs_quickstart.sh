#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
export JAX_PLATFORMS=cpu
export SAGEFLEX_TUTORIAL_TRACKING=disabled
export MPLCONFIGDIR="${XDG_CACHE_HOME:-$REPO_ROOT/.cache}/matplotlib"

# The public example must run in an empty directory with the installed library.
workdir="$(mktemp -d)"
cd "$workdir"
workdir="$(pwd -P)"
trap 'cd "$REPO_ROOT" && rm -r -- "$workdir"' EXIT
uv run --project "$REPO_ROOT" python "$REPO_ROOT/docs/quickstart.py"

# Exercise CLI data setup, training and replay with the two-site test fixture.
run_cli() {
    uv run --project "$REPO_ROOT" sageflex "$@"
}
config=ippo_smoke_2node.py
cp "$REPO_ROOT/tests/configs/hems/$config" .
printf '24\n15\n8\nno\n' | run_cli init-data --config "$config"
run_cli verify-data data/hems --config "$config"

training_output="$(run_cli train "$config")"
printf '%s\n' "$training_output"
run_directory="$(
    printf '%s\n' "$training_output" \
        | sed -n 's/\r$//; s/^Run bundle: //p' \
        | tail -n 1
)"
if [[ -z "$run_directory" || ! -d "$run_directory" ]]; then
    echo "CLI training did not publish a run directory." >&2
    exit 1
fi

run_cli evaluate "$run_directory" \
    --seeds 1001 \
    --max-episodes 1
run_cli plot-dispatch "$run_directory" \
    --seed 1001 \
    --episode 0

run_cli --help >/dev/null
for command in init-data verify-data train evaluate plot-dispatch sweep; do
    run_cli "$command" --help >/dev/null
done
