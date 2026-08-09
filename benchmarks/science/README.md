# Science baseline protocol

These definitions are **practical pilots** for the complete scientific
workflow. They do not claim convergence. Canonical exported records live in
`results/`, and `render_baseline_docs.py` produces the reader-facing table from
those validated JSON files.

Each sweep fixes one candidate, trains seeds `3`, `7`, and `11`, selects
policies with validation cost, creates fresh final fits, and only then opens
the held-out test split. Tracking is disabled in every base config.

The three current intents are:

- `hems-ippo-pilot-v1`: three-home copper-plate HEMS with IPPO. HEMS
  differentiability remains certified only on its dedicated fixture; this RL
  fleet does not expand that certification boundary.
- `distnet-prdl-mappo-pilot-v2`: default IEEE13 distribution task with
  `prdl-mappo`. Differentiability certification is pending.
- `trans-distnet-prdl-mappo-pilot-v2`: default case14 + IEEE13 coupled task,
  without the manually stressed demo parameters. Differentiability
  certification is pending.

The checked-in `*-primal-dual-pilot-v1` result JSON files remain immutable
evidence from the removed `primal_dual_marl` implementation. They are accepted
by the schema and renderer but are not relabelled as v2 results. A v2 table row
requires a fresh sweep and export from the v2 config.

Run and export locally from the repository root, for example:

```bash
env \
  -u BLIS_NUM_THREADS \
  -u CUBLAS_WORKSPACE_CONFIG \
  -u CUDA_CACHE_DISABLE \
  -u CUDA_DEVICE_ORDER \
  -u CUDA_MODULE_LOADING \
  -u JAX_COMPILATION_CACHE_DIR \
  -u JAX_CHECK_TRACER_LEAKS \
  -u JAX_DEFAULT_MATMUL_PRECISION \
  -u JAX_DEFAULT_PRNG_IMPL \
  -u JAX_DEBUG_INFS \
  -u JAX_DEBUG_NANS \
  -u JAX_DISABLE_JIT \
  -u JAX_ENABLE_COMPILATION_CACHE \
  -u JAX_ENABLE_X64 \
  -u JAX_OPTIMIZATION_LEVEL \
  -u JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS \
  -u JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES \
  -u JAX_PLATFORM_NAME \
  -u JAX_PLATFORMS \
  -u JAX_RANDOM_SEED_OFFSET \
  -u JAX_THREEFRY_GPU_KERNEL_LOWERING \
  -u MKL_NUM_THREADS \
  -u NVIDIA_TF32_OVERRIDE \
  -u NUMEXPR_NUM_THREADS \
  -u OMP_NUM_THREADS \
  -u OPENBLAS_NUM_THREADS \
  -u PYTHONPATH \
  -u TF_GPU_ALLOCATOR \
  -u TF_NUM_INTEROP_THREADS \
  -u TF_NUM_INTRAOP_THREADS \
  -u VECLIB_MAXIMUM_THREADS \
  -u XLA_FLAGS \
  -u XLA_PYTHON_CLIENT_ALLOCATOR \
  -u XLA_PYTHON_CLIENT_MEM_FRACTION \
  -u XLA_PYTHON_CLIENT_PREALLOCATE \
  -u DYLD_FALLBACK_FRAMEWORK_PATH \
  -u DYLD_FALLBACK_LIBRARY_PATH \
  -u DYLD_FRAMEWORK_PATH \
  -u DYLD_INSERT_LIBRARIES \
  -u DYLD_LIBRARY_PATH \
  -u LD_AUDIT \
  -u LD_DEBUG \
  -u LD_LIBRARY_PATH \
  -u LD_PRELOAD \
  -u PJRT_NAMES_AND_LIBRARY_PATHS \
  CUDA_VISIBLE_DEVICES=0 \
  uv run --isolated --locked --extra cuda12 sageflex sweep \
  conf/sweeps/baselines/hems/ippo_pilot.py \
  --output sweeps/science/hems-ippo-pilot-v1

uv run --isolated --locked --extra cuda12 python \
  benchmarks/science/export_baseline.py \
  --baseline hems-ippo-pilot-v1 \
  --sweep-bundle sweeps/science/hems-ippo-pilot-v1 \
  --uv-extra cuda12 \
  --output sweeps/science/hems-ippo-pilot-v1/science-baseline.json
```

Use a clean committed checkout: the exporter binds every child and final fit to
its `RunBundle`, the current commit, and that commit's `uv.lock`. It also checks
the validation metric journal, complete final config, immutable evaluation
protocol, and exact held-out episode IDs. It rejects incomplete or non-finite
evidence, mixed provenance/runtime/data, fewer than three seeds, and any network
or solver failure. Base, selection-child, and final configs must all use
`tracking_mode="disabled"`; child and final runs must also have empty forbidden
and uncaptured numerical-environment audits. Raw per-training-seed rows retain
economic, termination, agent/global constraint, and solver KPIs. The recorded
command is repository relative. Neither the sweep, exporter, nor replay command
uploads or synchronizes code, data, or results.

After exporting all three records at one source commit, render the documentation
page with:

```bash
uv run python benchmarks/science/render_baseline_docs.py
```

The renderer revalidates each schema, seed order, aggregate cost, clean source,
lock identity, and shared dataset identity before writing
`docs/science-baselines.md`.
