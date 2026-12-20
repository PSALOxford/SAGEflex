# Reproducible performance benchmarks

These are historical measurements from the recorded source revisions, not
current-release performance claims. The old runners have been retired from
main. Run the commands below only at their recorded revisions; use the
{download}`paper guide <../demonstration_projects/PAPER.md>` for maintained experiments.

Every row below comes from a clean, isolated, lock-constrained schema-v0.2 JSON record. Compile time measures the first compiled update after the first Grain batch has been fetched; it includes transfer and execution. Steady time includes subsequent Grain batch retrieval, transfer, and learner execution, but excludes validation and artifact publication. Wall time includes environment/data construction, compilation, training, validation, and local artifact writes; it excludes outer `uv` setup. Profile data uses an isolated cold cache, so source validation and cache publication are included in wall time without touching the user cache. Peak RSS is process memory and peak device allocation is reported by JAX. The linked JSON files retain all unrounded values. Their canonical hashes prove internal self-consistency, not a digital signature or third-party attestation.

| Workload | Updates / batch / horizon | Hardware/runtime | Versions | Commit | Compile (s) | Steady (s) | Wall (s) | Environment steps/s | Peak memory | Evidence |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| Phase 7 CPU HEMS smoke | updates=1; B=1; T=4; steps=4; profile cache=cold; storage=memory | cpu (cpu); driver unavailable (The cpu backend does not use an NVIDIA GPU driver.); cpu; CPU AMD EPYC 7453 28-Core Processor; Linux-5.15.0-186-generic-x86_64-with-glibc2.35 | Python 3.12.12; SAGEflex 0.1.0; JAX 0.9.2; jaxlib 0.9.2; NumPy 2.4.4; Flax 0.10.7; Grain 0.2.18; Optax 0.2.8 | 418feea3ab1f9897b512a77dca5e96918a36e8ee | 2.590447 | 0.027463 | 9.847357 | 145.648475 | RSS 782,464 KiB; device unavailable (The cpu backend did not expose JAX allocator peak statistics.); host profiles 15,360 B; episode batch 1,920 B | [JSON](../tests/benchmarks/architecture/baselines/phase7-cpu-hems.json) |
| Phase 7 GPU HEMS, 500 updates | updates=500; B=500; T=96; steps=24,000,000; profile cache=cold; storage=memory | NVIDIA RTX PRO 5000 Blackwell (gpu); driver 610.43.02; PJRT C API cuda 12090; CPU AMD EPYC 7453 28-Core Processor; Linux-5.15.0-186-generic-x86_64-with-glibc2.35 | Python 3.12.12; SAGEflex 0.1.0; JAX 0.9.2; jaxlib 0.9.2; NumPy 2.4.4; Flax 0.10.7; Grain 0.2.18; Optax 0.2.8; jax-cuda12-pjrt 0.9.2; jax-cuda12-plugin 0.9.2 | 418feea3ab1f9897b512a77dca5e96918a36e8ee | 10.165638 | 28.073536 | 47.166434 | 854897.648183 | RSS 3,285,592 KiB; device 94,587,136 B; host profiles 15,360 B; episode batch 960,000 B | [JSON](../tests/benchmarks/architecture/baselines/phase7-gpu-hems.json) |

## Exact replay commands

Commands are rendered directly from each record's ordered `command` argument vector. Run them from the recorded source commit.

### 1. Phase 7 CPU HEMS smoke

Evidence: [`tests/benchmarks/architecture/baselines/phase7-cpu-hems.json`](../tests/benchmarks/architecture/baselines/phase7-cpu-hems.json)

```bash
env -u BLIS_NUM_THREADS -u CUBLAS_WORKSPACE_CONFIG -u CUDA_VISIBLE_DEVICES -u CUDA_CACHE_DISABLE -u CUDA_DEVICE_ORDER -u CUDA_MODULE_LOADING -u JAX_COMPILATION_CACHE_DIR -u JAX_CHECK_TRACER_LEAKS -u JAX_DEFAULT_MATMUL_PRECISION -u JAX_DEFAULT_PRNG_IMPL -u JAX_DEBUG_INFS -u JAX_DEBUG_NANS -u JAX_DISABLE_JIT -u JAX_ENABLE_COMPILATION_CACHE -u JAX_ENABLE_X64 -u JAX_OPTIMIZATION_LEVEL -u JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS -u JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES -u JAX_PLATFORM_NAME -u JAX_PLATFORMS -u JAX_RANDOM_SEED_OFFSET -u JAX_THREEFRY_GPU_KERNEL_LOWERING -u MKL_NUM_THREADS -u NVIDIA_TF32_OVERRIDE -u NUMEXPR_NUM_THREADS -u OMP_NUM_THREADS -u OPENBLAS_NUM_THREADS -u PYTHONPATH -u TF_GPU_ALLOCATOR -u TF_NUM_INTEROP_THREADS -u TF_NUM_INTRAOP_THREADS -u VECLIB_MAXIMUM_THREADS -u XLA_FLAGS -u XLA_PYTHON_CLIENT_ALLOCATOR -u XLA_PYTHON_CLIENT_MEM_FRACTION -u XLA_PYTHON_CLIENT_PREALLOCATE -u DYLD_FALLBACK_FRAMEWORK_PATH -u DYLD_FALLBACK_LIBRARY_PATH -u DYLD_FRAMEWORK_PATH -u DYLD_INSERT_LIBRARIES -u DYLD_LIBRARY_PATH -u LD_AUDIT -u LD_DEBUG -u LD_LIBRARY_PATH -u LD_PRELOAD -u PJRT_NAMES_AND_LIBRARY_PATHS JAX_ENABLE_COMPILATION_CACHE=false JAX_PLATFORMS=cpu uv run --isolated --locked python tests/benchmarks/architecture/benchmark_runtime.py runtime --accelerator cpu --profile-cache-state cold --label 'Phase 7 CPU HEMS smoke' --output tests/benchmarks/architecture/baselines/phase7-cpu-hems.json conf/ippo_hems_smoke_2node.py
```

### 2. Phase 7 GPU HEMS, 500 updates

Evidence: [`tests/benchmarks/architecture/baselines/phase7-gpu-hems.json`](../tests/benchmarks/architecture/baselines/phase7-gpu-hems.json)

```bash
env -u BLIS_NUM_THREADS -u CUBLAS_WORKSPACE_CONFIG -u CUDA_VISIBLE_DEVICES -u CUDA_CACHE_DISABLE -u CUDA_DEVICE_ORDER -u CUDA_MODULE_LOADING -u JAX_COMPILATION_CACHE_DIR -u JAX_CHECK_TRACER_LEAKS -u JAX_DEFAULT_MATMUL_PRECISION -u JAX_DEFAULT_PRNG_IMPL -u JAX_DEBUG_INFS -u JAX_DEBUG_NANS -u JAX_DISABLE_JIT -u JAX_ENABLE_COMPILATION_CACHE -u JAX_ENABLE_X64 -u JAX_OPTIMIZATION_LEVEL -u JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS -u JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES -u JAX_PLATFORM_NAME -u JAX_PLATFORMS -u JAX_RANDOM_SEED_OFFSET -u JAX_THREEFRY_GPU_KERNEL_LOWERING -u MKL_NUM_THREADS -u NVIDIA_TF32_OVERRIDE -u NUMEXPR_NUM_THREADS -u OMP_NUM_THREADS -u OPENBLAS_NUM_THREADS -u PYTHONPATH -u TF_GPU_ALLOCATOR -u TF_NUM_INTEROP_THREADS -u TF_NUM_INTRAOP_THREADS -u VECLIB_MAXIMUM_THREADS -u XLA_FLAGS -u XLA_PYTHON_CLIENT_ALLOCATOR -u XLA_PYTHON_CLIENT_MEM_FRACTION -u XLA_PYTHON_CLIENT_PREALLOCATE -u DYLD_FALLBACK_FRAMEWORK_PATH -u DYLD_FALLBACK_LIBRARY_PATH -u DYLD_FRAMEWORK_PATH -u DYLD_INSERT_LIBRARIES -u DYLD_LIBRARY_PATH -u LD_AUDIT -u LD_DEBUG -u LD_LIBRARY_PATH -u LD_PRELOAD -u PJRT_NAMES_AND_LIBRARY_PATHS CUDA_VISIBLE_DEVICES=0 CUDA_CACHE_DISABLE=1 JAX_ENABLE_COMPILATION_CACHE=false uv run --isolated --locked --extra cuda12 python tests/benchmarks/architecture/benchmark_runtime.py runtime --accelerator cuda12 --profile-cache-state cold --label 'Phase 7 GPU HEMS, 500 updates' --output tests/benchmarks/architecture/baselines/phase7-gpu-hems.json conf/ippo_hems.py
```
