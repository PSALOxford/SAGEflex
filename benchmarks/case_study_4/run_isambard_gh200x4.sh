#!/usr/bin/env bash
# Submit from the prepared checkout root with sbatch.
#SBATCH --job-name=cs4-gh200x4-b16-e16
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=400G
#SBATCH --time=04:00:00
#SBATCH --output=cs4-gh200x4-%j.log
set -euo pipefail
ulimit -c 0
cd "$SLURM_SUBMIT_DIR"

# Remove earlier tuning overrides before applying the measured configuration.
unset XLA_FLAGS XLA_PYTHON_CLIENT_PREALLOCATE XLA_PYTHON_CLIENT_MEM_FRACTION
unset TF_GPU_ALLOCATOR NCCL_LAUNCH_MODE NCCL_BUFFSIZE
export JAX_PLATFORMS=cuda JAX_ENABLE_X64=true JAX_DEFAULT_MATMUL_PRECISION=highest
export XLA_PYTHON_CLIENT_ALLOCATOR=cuda_async
# Pass large constants to the compiled update and allocate device memory on demand.
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_USE_SIMPLIFIED_JAXPR_CONSTANTS=true
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/src:$PWD"

output="benchmarks/case_study_4/results/isambard-gh200x4/job-$SLURM_JOB_ID"
mkdir -p "$output"
nvidia-smi > "$output/hardware.txt"
printf 'Training output: %s\n' "$PWD/$output"
exec .venv/bin/python -u benchmarks/case_study_4/run.py \
    --stage train \
    --config benchmarks/case_study_4/config_isambard_gh200x4.py \
    --output "$output" > "$output/train.log" 2>&1
