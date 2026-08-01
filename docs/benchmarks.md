# Reproducible performance benchmarks

SAGEflex reports benchmark numbers only from measured
`sageflex-architecture-baseline-0.2` JSON records. A record must identify a
clean source commit, the locked numerical package versions, the JAX runtime and
sole visible hardware device, accelerator driver, compilation and steady-state
time, workload shape, throughput, host memory, device memory, validated run and
dataset identities, and a canonical replay command.
The v0.2 record also stores privacy-sanitized RunBundle core evidence and
benchmark-only timing/memory evidence under one canonical SHA. Host names are
omitted and dataset paths are repository-relative. This is self-consistency and
reconstruction evidence, not a digital signature or third-party attestation.

No Phase 7 measurement is shown yet. It must be generated from the frozen Phase
7 commit in a clean checkout; historical Phase 0--4 records remain regression
evidence but do not contain the complete v0.2 provenance contract.

## Record clean CPU and GPU runs

From a clean checkout of the commit being measured, record the CPU smoke:

```bash
JAX_ENABLE_COMPILATION_CACHE=false JAX_PLATFORMS=cpu \
uv run --isolated --locked python \
  benchmarks/architecture/benchmark_runtime.py runtime \
  --accelerator cpu \
  --profile-cache-state cold \
  --label "Phase 7 CPU HEMS smoke" \
  --output benchmarks/architecture/baselines/phase7-cpu-hems.json \
  conf/ippo_hems_smoke_2node.py
```

Record the representative GPU workload separately so compilation and allocator
state belong to one fresh process:

```bash
CUDA_VISIBLE_DEVICES=0 CUDA_CACHE_DISABLE=1 \
JAX_ENABLE_COMPILATION_CACHE=false \
uv run --isolated --locked --extra cuda12 python \
  benchmarks/architecture/benchmark_runtime.py runtime \
  --accelerator cuda12 \
  --profile-cache-state cold \
  --label "Phase 7 GPU HEMS, 500 updates" \
  --output benchmarks/architecture/baselines/phase7-gpu-hems.json \
  conf/ippo_hems.py
```

Each record must start in a clean worktree. Collect CPU and GPU evidence in
separate clean worktrees at the same commit, then copy the JSON files to these
same repository-relative paths in the documentation checkout.

Then render this page strictly from those records:

```bash
uv run --isolated --locked python \
  benchmarks/architecture/render_benchmark_docs.py \
  benchmarks/architecture/baselines/phase7-cpu-hems.json \
  benchmarks/architecture/baselines/phase7-gpu-hems.json \
  --output docs/benchmarks.md
```

The recorder rejects dirty worktrees, enabled W&B tracking, and persistent
compilation caches; the commands explicitly disable both the JAX compilation
cache and, for CUDA, the driver cache. It also rejects `PYTHONPATH`, external
PJRT or `LD_`/`DYLD_`
dynamic-loader overrides, and unknown controls under the explicitly guarded
numerical-runtime prefixes, as well as untracked configs or required dataset
sources, non-reconstructable sources, and any device other than local JAX
device zero. Canonical replay commands clear all known captured and forbidden
runtime variables before applying recorded values. The cold profile-cache mode
uses a fresh temporary OS cache, requires a measured cache miss, and never
touches the user cache; its CSV validation and cache publication are included
in wall time. The renderer rejects schema-v0.1 records, mixed commits or
lockfiles, unrecorded lock deviations, hashes that do
not match the recorded Git commit (including manifest and required CSV bytes),
and non-canonical replay commands. It recomputes table metrics from the
hash-bound RunBundle evidence and copies each measured command into the
generated page without substituting paths or hyperparameters.
