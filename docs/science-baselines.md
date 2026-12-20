# Reproducible science baselines

The original JSON records are retained unchanged. Their export tools have
been retired from main; the commands below require the recorded source
revision. See the {download}`paper guide <../demonstration_projects/PAPER.md>` for current experiments.

These are three-seed **practical protocol calibrations**, not convergence claims. Each sweep locks its single candidate from validation cost, creates three fresh train-only final fits, and only then evaluates their selected policies on the held-out test episodes. Cost and constraint outcomes below are test results; the untouched JSON retains every seed, constraint, solver, policy hash, report hash, source, dataset, lockfile, and runtime identity.

**Historical protocol notice:** these immutable v0.1 records were generated before proportional time-series splits became strictly chronological. Their recorded train/validation/test IDs were shuffled by the old split protocol, so the numbers remain reproducible only at the pinned source commit and must not be treated as current reference results. New baselines require regeneration with chronological splits.

| Task | Algorithm | Test economic cost (GBP, mean ± population std) | Test coverage | Reliability | Differentiability | Runtime | Commit | Evidence |
| --- | --- | ---: | --- | --- | --- | --- | --- | --- |
| HEMS | ippo | 27.549373 ± 0.230003 | 3 seeds × 2 episodes | network failures 0; solver failures 0; non-finite residuals 0; max residual 0.000e+00 | fixture only (hems-copper-plate/action-v2) | NVIDIA RTX PRO 5000 Blackwell; driver 610.43.02; Python 3.12.12; JAX 0.9.2 | 6cd5176f4e2a1265041b5ace88ec01b86a702253 | [JSON](../tests/benchmarks/science/results/hems-ippo-pilot-v1.json) |
| Distribution (IEEE13) | primal_dual_marl | 921.683852 ± 104.531726 | 3 seeds × 2 episodes | network failures 0; solver failures 0; non-finite residuals 0; max residual 9.951e-04 | pending (DistNet-v0/pending) | NVIDIA RTX PRO 5000 Blackwell; driver 610.43.02; Python 3.12.12; JAX 0.9.2 | 6cd5176f4e2a1265041b5ace88ec01b86a702253 | [JSON](../tests/benchmarks/science/results/distnet-primal-dual-pilot-v1.json) |
| Transmission-distribution (case14 + IEEE13) | primal_dual_marl | 931.936549 ± 93.691273 | 3 seeds × 2 episodes | network failures 0; solver failures 0; non-finite residuals 0; max residual 9.964e-04 | pending (TransDistNet-v0/pending) | NVIDIA RTX A6000; driver 610.43.02; Python 3.12.12; JAX 0.9.2 | 6cd5176f4e2a1265041b5ace88ec01b86a702253 | [JSON](../tests/benchmarks/science/results/trans-distnet-primal-dual-pilot-v1.json) |

## Per-seed held-out results

A normal horizon ending is reported as `truncated`; `terminated` records an early task or solver failure. Constraint entries show the largest event-frequency field in each scope, not a weighted score.

| Task | Training seed | Cost mean (GBP) | Episodes / steps | Terminated / truncated | Highest agent violation | Highest global violation | Solver max residual |
| --- | ---: | ---: | --- | --- | --- | --- | ---: |
| HEMS | 3 | 27.527314 | 2 / 192 | 0 / 2 | temp_step 0.9219 | substation 0.0052 | 0.000e+00 |
| HEMS | 7 | 27.841450 | 2 / 192 | 0 / 2 | temp_step 0.9184 | substation 0.0052 | 0.000e+00 |
| HEMS | 11 | 27.279357 | 2 / 192 | 0 / 2 | soc_step 0.8611 | substation 0.0000 | 0.000e+00 |
| Distribution (IEEE13) | 3 | 942.242155 | 2 / 192 | 0 / 2 | soc_step 0.7812 | voltage 0.0885 | 9.713e-04 |
| Distribution (IEEE13) | 7 | 1038.185375 | 2 / 192 | 0 / 2 | soc_step 0.9219 | voltage 0.0104 | 9.951e-04 |
| Distribution (IEEE13) | 11 | 784.624025 | 2 / 192 | 0 / 2 | soc_step 0.7448 | voltage 0.0000 | 9.823e-04 |
| Transmission-distribution (case14 + IEEE13) | 3 | 1032.727901 | 2 / 192 | 0 / 2 | temp_step 0.9844 | transmission_voltage 1.0000 | 9.908e-04 |
| Transmission-distribution (case14 + IEEE13) | 7 | 956.025162 | 2 / 192 | 0 / 2 | soc_step 0.8906 | transmission_voltage 1.0000 | 9.964e-04 |
| Transmission-distribution (case14 + IEEE13) | 11 | 807.056583 | 2 / 192 | 0 / 2 | soc_step 0.5347 | transmission_voltage 1.0000 | 9.851e-04 |

## Protocol and certification boundary

All records use deterministic independent evaluation with seed `314159`, the current-observation information set, legacy shuffled split seed `20260801`, training seeds `3`, `7`, and `11`, and `train_only` final fits. These historical split semantics are not the current chronological protocol. HEMS gradients are certified only for the dedicated fixture named by its evidence; the HEMS RL fleet does not inherit that certificate. The distribution record remains pending at its pinned source commit; the later `distnet-implicit/action-v1` certificate does not apply retroactively. The coupled record likewise remains pending at its pinned source commit; the later `trans-distnet-implicit/action-v1` certificate does not apply retroactively.

## Exact replay commands

Run each command from the recorded source commit. The commands clear numerically relevant ambient variables and expose exactly one GPU.

### 1. HEMS

Evidence: [`tests/benchmarks/science/results/hems-ippo-pilot-v1.json`](../tests/benchmarks/science/results/hems-ippo-pilot-v1.json)

```bash
# Generate the sweep and held-out final evaluations.
env -u BLIS_NUM_THREADS -u CUBLAS_WORKSPACE_CONFIG -u CUDA_CACHE_DISABLE -u CUDA_DEVICE_ORDER -u CUDA_MODULE_LOADING -u JAX_COMPILATION_CACHE_DIR -u JAX_CHECK_TRACER_LEAKS -u JAX_DEFAULT_MATMUL_PRECISION -u JAX_DEFAULT_PRNG_IMPL -u JAX_DEBUG_INFS -u JAX_DEBUG_NANS -u JAX_DISABLE_JIT -u JAX_ENABLE_COMPILATION_CACHE -u JAX_ENABLE_X64 -u JAX_OPTIMIZATION_LEVEL -u JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS -u JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES -u JAX_PLATFORM_NAME -u JAX_PLATFORMS -u JAX_RANDOM_SEED_OFFSET -u JAX_THREEFRY_GPU_KERNEL_LOWERING -u MKL_NUM_THREADS -u NVIDIA_TF32_OVERRIDE -u NUMEXPR_NUM_THREADS -u OMP_NUM_THREADS -u OPENBLAS_NUM_THREADS -u PYTHONPATH -u TF_GPU_ALLOCATOR -u TF_NUM_INTEROP_THREADS -u TF_NUM_INTRAOP_THREADS -u VECLIB_MAXIMUM_THREADS -u XLA_FLAGS -u XLA_PYTHON_CLIENT_ALLOCATOR -u XLA_PYTHON_CLIENT_MEM_FRACTION -u XLA_PYTHON_CLIENT_PREALLOCATE -u DYLD_FALLBACK_FRAMEWORK_PATH -u DYLD_FALLBACK_LIBRARY_PATH -u DYLD_FRAMEWORK_PATH -u DYLD_INSERT_LIBRARIES -u DYLD_LIBRARY_PATH -u LD_AUDIT -u LD_DEBUG -u LD_LIBRARY_PATH -u LD_PRELOAD -u PJRT_NAMES_AND_LIBRARY_PATHS CUDA_VISIBLE_DEVICES=0 uv run --isolated --locked --extra cuda12 sageflex sweep conf/sweeps/baselines/hems_ippo_pilot.py --output sweeps/science/hems-ippo-pilot-v1

# Validate and export the canonical JSON evidence.
env -u BLIS_NUM_THREADS -u CUBLAS_WORKSPACE_CONFIG -u CUDA_CACHE_DISABLE -u CUDA_DEVICE_ORDER -u CUDA_MODULE_LOADING -u JAX_COMPILATION_CACHE_DIR -u JAX_CHECK_TRACER_LEAKS -u JAX_DEFAULT_MATMUL_PRECISION -u JAX_DEFAULT_PRNG_IMPL -u JAX_DEBUG_INFS -u JAX_DEBUG_NANS -u JAX_DISABLE_JIT -u JAX_ENABLE_COMPILATION_CACHE -u JAX_ENABLE_X64 -u JAX_OPTIMIZATION_LEVEL -u JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS -u JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES -u JAX_PLATFORM_NAME -u JAX_PLATFORMS -u JAX_RANDOM_SEED_OFFSET -u JAX_THREEFRY_GPU_KERNEL_LOWERING -u MKL_NUM_THREADS -u NVIDIA_TF32_OVERRIDE -u NUMEXPR_NUM_THREADS -u OMP_NUM_THREADS -u OPENBLAS_NUM_THREADS -u PYTHONPATH -u TF_GPU_ALLOCATOR -u TF_NUM_INTEROP_THREADS -u TF_NUM_INTRAOP_THREADS -u VECLIB_MAXIMUM_THREADS -u XLA_FLAGS -u XLA_PYTHON_CLIENT_ALLOCATOR -u XLA_PYTHON_CLIENT_MEM_FRACTION -u XLA_PYTHON_CLIENT_PREALLOCATE -u DYLD_FALLBACK_FRAMEWORK_PATH -u DYLD_FALLBACK_LIBRARY_PATH -u DYLD_FRAMEWORK_PATH -u DYLD_INSERT_LIBRARIES -u DYLD_LIBRARY_PATH -u LD_AUDIT -u LD_DEBUG -u LD_LIBRARY_PATH -u LD_PRELOAD -u PJRT_NAMES_AND_LIBRARY_PATHS CUDA_VISIBLE_DEVICES=0 uv run --isolated --locked --extra cuda12 python tests/benchmarks/science/export_baseline.py --baseline hems-ippo-pilot-v1 --sweep-bundle sweeps/science/hems-ippo-pilot-v1 --uv-extra cuda12 --output sweeps/science/hems-ippo-pilot-v1/science-baseline.json
```

### 2. Distribution (IEEE13)

Evidence: [`tests/benchmarks/science/results/distnet-primal-dual-pilot-v1.json`](../tests/benchmarks/science/results/distnet-primal-dual-pilot-v1.json)

```bash
# Generate the sweep and held-out final evaluations.
env -u BLIS_NUM_THREADS -u CUBLAS_WORKSPACE_CONFIG -u CUDA_CACHE_DISABLE -u CUDA_DEVICE_ORDER -u CUDA_MODULE_LOADING -u JAX_COMPILATION_CACHE_DIR -u JAX_CHECK_TRACER_LEAKS -u JAX_DEFAULT_MATMUL_PRECISION -u JAX_DEFAULT_PRNG_IMPL -u JAX_DEBUG_INFS -u JAX_DEBUG_NANS -u JAX_DISABLE_JIT -u JAX_ENABLE_COMPILATION_CACHE -u JAX_ENABLE_X64 -u JAX_OPTIMIZATION_LEVEL -u JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS -u JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES -u JAX_PLATFORM_NAME -u JAX_PLATFORMS -u JAX_RANDOM_SEED_OFFSET -u JAX_THREEFRY_GPU_KERNEL_LOWERING -u MKL_NUM_THREADS -u NVIDIA_TF32_OVERRIDE -u NUMEXPR_NUM_THREADS -u OMP_NUM_THREADS -u OPENBLAS_NUM_THREADS -u PYTHONPATH -u TF_GPU_ALLOCATOR -u TF_NUM_INTEROP_THREADS -u TF_NUM_INTRAOP_THREADS -u VECLIB_MAXIMUM_THREADS -u XLA_FLAGS -u XLA_PYTHON_CLIENT_ALLOCATOR -u XLA_PYTHON_CLIENT_MEM_FRACTION -u XLA_PYTHON_CLIENT_PREALLOCATE -u DYLD_FALLBACK_FRAMEWORK_PATH -u DYLD_FALLBACK_LIBRARY_PATH -u DYLD_FRAMEWORK_PATH -u DYLD_INSERT_LIBRARIES -u DYLD_LIBRARY_PATH -u LD_AUDIT -u LD_DEBUG -u LD_LIBRARY_PATH -u LD_PRELOAD -u PJRT_NAMES_AND_LIBRARY_PATHS CUDA_VISIBLE_DEVICES=0 uv run --isolated --locked --extra cuda12 sageflex sweep conf/sweeps/baselines/distnet_primal_dual_pilot.py --output sweeps/science/distnet-primal-dual-pilot-v1

# Validate and export the canonical JSON evidence.
env -u BLIS_NUM_THREADS -u CUBLAS_WORKSPACE_CONFIG -u CUDA_CACHE_DISABLE -u CUDA_DEVICE_ORDER -u CUDA_MODULE_LOADING -u JAX_COMPILATION_CACHE_DIR -u JAX_CHECK_TRACER_LEAKS -u JAX_DEFAULT_MATMUL_PRECISION -u JAX_DEFAULT_PRNG_IMPL -u JAX_DEBUG_INFS -u JAX_DEBUG_NANS -u JAX_DISABLE_JIT -u JAX_ENABLE_COMPILATION_CACHE -u JAX_ENABLE_X64 -u JAX_OPTIMIZATION_LEVEL -u JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS -u JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES -u JAX_PLATFORM_NAME -u JAX_PLATFORMS -u JAX_RANDOM_SEED_OFFSET -u JAX_THREEFRY_GPU_KERNEL_LOWERING -u MKL_NUM_THREADS -u NVIDIA_TF32_OVERRIDE -u NUMEXPR_NUM_THREADS -u OMP_NUM_THREADS -u OPENBLAS_NUM_THREADS -u PYTHONPATH -u TF_GPU_ALLOCATOR -u TF_NUM_INTEROP_THREADS -u TF_NUM_INTRAOP_THREADS -u VECLIB_MAXIMUM_THREADS -u XLA_FLAGS -u XLA_PYTHON_CLIENT_ALLOCATOR -u XLA_PYTHON_CLIENT_MEM_FRACTION -u XLA_PYTHON_CLIENT_PREALLOCATE -u DYLD_FALLBACK_FRAMEWORK_PATH -u DYLD_FALLBACK_LIBRARY_PATH -u DYLD_FRAMEWORK_PATH -u DYLD_INSERT_LIBRARIES -u DYLD_LIBRARY_PATH -u LD_AUDIT -u LD_DEBUG -u LD_LIBRARY_PATH -u LD_PRELOAD -u PJRT_NAMES_AND_LIBRARY_PATHS CUDA_VISIBLE_DEVICES=0 uv run --isolated --locked --extra cuda12 python tests/benchmarks/science/export_baseline.py --baseline distnet-primal-dual-pilot-v1 --sweep-bundle sweeps/science/distnet-primal-dual-pilot-v1 --uv-extra cuda12 --output sweeps/science/distnet-primal-dual-pilot-v1/science-baseline.json
```

### 3. Transmission-distribution (case14 + IEEE13)

Evidence: [`tests/benchmarks/science/results/trans-distnet-primal-dual-pilot-v1.json`](../tests/benchmarks/science/results/trans-distnet-primal-dual-pilot-v1.json)

```bash
# Generate the sweep and held-out final evaluations.
env -u BLIS_NUM_THREADS -u CUBLAS_WORKSPACE_CONFIG -u CUDA_CACHE_DISABLE -u CUDA_DEVICE_ORDER -u CUDA_MODULE_LOADING -u JAX_COMPILATION_CACHE_DIR -u JAX_CHECK_TRACER_LEAKS -u JAX_DEFAULT_MATMUL_PRECISION -u JAX_DEFAULT_PRNG_IMPL -u JAX_DEBUG_INFS -u JAX_DEBUG_NANS -u JAX_DISABLE_JIT -u JAX_ENABLE_COMPILATION_CACHE -u JAX_ENABLE_X64 -u JAX_OPTIMIZATION_LEVEL -u JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS -u JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES -u JAX_PLATFORM_NAME -u JAX_PLATFORMS -u JAX_RANDOM_SEED_OFFSET -u JAX_THREEFRY_GPU_KERNEL_LOWERING -u MKL_NUM_THREADS -u NVIDIA_TF32_OVERRIDE -u NUMEXPR_NUM_THREADS -u OMP_NUM_THREADS -u OPENBLAS_NUM_THREADS -u PYTHONPATH -u TF_GPU_ALLOCATOR -u TF_NUM_INTEROP_THREADS -u TF_NUM_INTRAOP_THREADS -u VECLIB_MAXIMUM_THREADS -u XLA_FLAGS -u XLA_PYTHON_CLIENT_ALLOCATOR -u XLA_PYTHON_CLIENT_MEM_FRACTION -u XLA_PYTHON_CLIENT_PREALLOCATE -u DYLD_FALLBACK_FRAMEWORK_PATH -u DYLD_FALLBACK_LIBRARY_PATH -u DYLD_FRAMEWORK_PATH -u DYLD_INSERT_LIBRARIES -u DYLD_LIBRARY_PATH -u LD_AUDIT -u LD_DEBUG -u LD_LIBRARY_PATH -u LD_PRELOAD -u PJRT_NAMES_AND_LIBRARY_PATHS CUDA_VISIBLE_DEVICES=1 uv run --isolated --locked --extra cuda12 sageflex sweep conf/sweeps/baselines/trans_distnet_primal_dual_pilot.py --output sweeps/science/trans-distnet-primal-dual-pilot-v1

# Validate and export the canonical JSON evidence.
env -u BLIS_NUM_THREADS -u CUBLAS_WORKSPACE_CONFIG -u CUDA_CACHE_DISABLE -u CUDA_DEVICE_ORDER -u CUDA_MODULE_LOADING -u JAX_COMPILATION_CACHE_DIR -u JAX_CHECK_TRACER_LEAKS -u JAX_DEFAULT_MATMUL_PRECISION -u JAX_DEFAULT_PRNG_IMPL -u JAX_DEBUG_INFS -u JAX_DEBUG_NANS -u JAX_DISABLE_JIT -u JAX_ENABLE_COMPILATION_CACHE -u JAX_ENABLE_X64 -u JAX_OPTIMIZATION_LEVEL -u JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS -u JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES -u JAX_PLATFORM_NAME -u JAX_PLATFORMS -u JAX_RANDOM_SEED_OFFSET -u JAX_THREEFRY_GPU_KERNEL_LOWERING -u MKL_NUM_THREADS -u NVIDIA_TF32_OVERRIDE -u NUMEXPR_NUM_THREADS -u OMP_NUM_THREADS -u OPENBLAS_NUM_THREADS -u PYTHONPATH -u TF_GPU_ALLOCATOR -u TF_NUM_INTEROP_THREADS -u TF_NUM_INTRAOP_THREADS -u VECLIB_MAXIMUM_THREADS -u XLA_FLAGS -u XLA_PYTHON_CLIENT_ALLOCATOR -u XLA_PYTHON_CLIENT_MEM_FRACTION -u XLA_PYTHON_CLIENT_PREALLOCATE -u DYLD_FALLBACK_FRAMEWORK_PATH -u DYLD_FALLBACK_LIBRARY_PATH -u DYLD_FRAMEWORK_PATH -u DYLD_INSERT_LIBRARIES -u DYLD_LIBRARY_PATH -u LD_AUDIT -u LD_DEBUG -u LD_LIBRARY_PATH -u LD_PRELOAD -u PJRT_NAMES_AND_LIBRARY_PATHS CUDA_VISIBLE_DEVICES=1 uv run --isolated --locked --extra cuda12 python tests/benchmarks/science/export_baseline.py --baseline trans-distnet-primal-dual-pilot-v1 --sweep-bundle sweeps/science/trans-distnet-primal-dual-pilot-v1 --uv-extra cuda12 --output sweeps/science/trans-distnet-primal-dual-pilot-v1/science-baseline.json
```
