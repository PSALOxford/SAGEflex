#!/usr/bin/env bash
#SBATCH --job-name=cs4-gh200x4-evaluation
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=400G
#SBATCH --time=04:00:00
#SBATCH --output=cs4-postprocess-%j.log
set -euo pipefail
ulimit -c 0
cd "$SLURM_SUBMIT_DIR"
unset XLA_FLAGS XLA_PYTHON_CLIENT_PREALLOCATE XLA_PYTHON_CLIENT_MEM_FRACTION
unset TF_GPU_ALLOCATOR NCCL_LAUNCH_MODE NCCL_BUFFSIZE
export JAX_PLATFORMS=cuda JAX_ENABLE_X64=true JAX_DEFAULT_MATMUL_PRECISION=highest
export XLA_PYTHON_CLIENT_ALLOCATOR=cuda_async
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
export PYTHONPATH="$PWD/src:$PWD"
# Pass the training job ID to sbatch. The training job owns this directory.
output="benchmarks/case_study_4/results/isambard-gh200x4/job-${1}"
srun --gpu-bind=single:1 --output="$output/worker-%t.log" \
    .venv/bin/python -u -m benchmarks.case_study_4.replay "$output" shard
.venv/bin/python -m benchmarks.case_study_4.replay "$output" merge
