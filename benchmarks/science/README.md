# Science baseline protocol

These definitions are **practical pilots** for the complete scientific
workflow. They do not claim convergence and this directory contains no
canonical result files.

Each sweep fixes one candidate, trains seeds `3`, `7`, and `11`, selects
policies with validation cost, creates fresh final fits, and only then opens
the held-out test split. Tracking is disabled in every base config.

The three current intents are:

- `hems-ippo-pilot-v1`: three-home copper-plate HEMS with IPPO. HEMS
  differentiability remains certified only on its dedicated fixture; this RL
  fleet does not expand that certification boundary.
- `distnet-primal-dual-pilot-v1`: default IEEE13 distribution task with
  primal-dual MARL. Differentiability certification is pending.
- `trans-distnet-primal-dual-pilot-v1`: default case14 + IEEE13 coupled task,
  without the manually stressed demo parameters. Differentiability
  certification is pending.

Run and export locally from the repository root, for example:

```bash
env \
  -u CUDA_CACHE_DISABLE \
  -u JAX_COMPILATION_CACHE_DIR \
  -u JAX_CHECK_TRACER_LEAKS \
  -u JAX_DEFAULT_MATMUL_PRECISION \
  -u JAX_DEBUG_INFS \
  -u JAX_DEBUG_NANS \
  -u JAX_DISABLE_JIT \
  -u JAX_ENABLE_COMPILATION_CACHE \
  -u JAX_ENABLE_X64 \
  -u JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS \
  -u JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES \
  -u JAX_PLATFORMS \
  -u PYTHONPATH \
  -u TF_GPU_ALLOCATOR \
  -u XLA_FLAGS \
  -u XLA_PYTHON_CLIENT_ALLOCATOR \
  -u XLA_PYTHON_CLIENT_MEM_FRACTION \
  -u XLA_PYTHON_CLIENT_PREALLOCATE \
  CUDA_VISIBLE_DEVICES=0 \
  uv run --isolated --locked --extra cuda12 sageflex sweep \
  conf/sweeps/baselines/hems_ippo_pilot.py \
  --output sweeps/science/hems-ippo-pilot-v1

uv run --isolated --locked --extra cuda12 python benchmarks/science/export_baseline.py \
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
or solver failure. Raw per-training-seed rows retain economic, termination,
agent/global constraint, and solver KPIs. The recorded command is repository
relative and no command uploads or synchronizes results.
