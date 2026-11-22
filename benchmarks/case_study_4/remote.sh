#!/usr/bin/env bash
# Run the same local entry inside an existing GPU allocation.
set -euo pipefail
output=${1:?New output directory required}
shift
export JAX_PLATFORMS=cuda JAX_ENABLE_X64=true JAX_DEFAULT_MATMUL_PRECISION=highest
export XLA_PYTHON_CLIENT_ALLOCATOR=cuda_async XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS='--xla_disable_hlo_passes=constant_folding --xla_gpu_autotune_level=0'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="${PWD}/src:${PWD}"
exec uv run --no-sync python benchmarks/case_study_4/run.py --output "$output" "$@"
