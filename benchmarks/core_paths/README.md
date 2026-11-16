# Core construction, training and evaluation comparison

Use `run.py` to compare two source trees through the same public APIs. Every
configured device remains present. The script does not substitute an aggregate
passive load, change the physical equations, or microbatch agents.

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/path/to/old-source \
  uv run python benchmarks/core_paths/run.py \
  --config conf/hems/ippo.py --agents 100 --output /tmp/core-before

CUDA_VISIBLE_DEVICES=0 uv run python benchmarks/core_paths/run.py \
  --config conf/hems/ippo.py --agents 100 \
  --policy-from /tmp/core-before/policy.msgpack --output /tmp/core-after

uv run python benchmarks/core_paths/compare.py \
  /tmp/core-before /tmp/core-after --output /tmp/core-comparison.json
```

The default data path is `data/test`; prepare and verify this package first, or
pass `--data-path` with another verified package. The script uses shared profile
assignment, two parallel training environments and a chronological 25% test
split. These overrides are fixed for the comparison, not recommended training
settings. `--network` selects a different network without changing other config
fields. `--solver` selects an implicit-Z-bus distribution solver.

For construction alone, pass `--construction-only --agents 100000` to both
invocations and omit `--policy-from`. Populate both source trees' profile caches
before comparing warm construction. The comparison excludes construction
speedups when the recorded cache-hit states differ.

## Measurement boundary

- Construction includes the public environment, profile provider and metadata
  build. `physical_devices` records the full population.
- A fixed-action episode saves the complete physical trajectory. A one-step
  cost-plus-constraint objective saves its action gradient for continuous
  actions.
- One learner update is compiled and warmed first. Three synchronized calls
  reuse the same initial learner state and profile batch; their median measures
  execution, not learning progress.
- Evaluation uses one held-out episode, the same seed and the same saved policy
  weights in both source trees. The first call includes compilation; the median
  of the next two measures steady execution.
- Each run saves Python source, script and config hashes, runtime versions,
  dataset identity, cache key and split episode IDs.

`compare.py` requires identical metadata, integer counts and applicability
counts. Physical outputs, action gradients and fixed-policy KPIs use explicit
floating tolerances. Converged iterative solves can stop at different residuals;
their residual differences remain visible. Updated neural-network weights are
diagnostic, not a bitwise reproducibility claim on GPU.

Run each measurement in a separate process on the same idle GPU. Preserve the
script used for a completed measurement if it changes later. Host maximum RSS
includes saved verification arrays and is not a pure constructor-memory or GPU
peak-memory measurement. These paired runs do not establish H100 or million-agent
performance, or long-training return equivalence.

## Complete-episode gradient accumulation

`episode_accumulation.py` compares equal episode batches with different
physical parallelism. For example, on GPU0 with cuDSS installed:

```bash
CUDA_VISIBLE_DEVICES=0 uv run python benchmarks/core_paths/episode_accumulation.py \
  --config conf/distnet/prdl_gradmap_ieee13.py --output /tmp/accumulation/gradmap
CUDA_VISIBLE_DEVICES=0 uv run python benchmarks/core_paths/episode_accumulation.py \
  --config conf/distnet/prdl_gradma_ieee13.py --output /tmp/accumulation/gradma
```

Defaults compare `num_parallel_envs=10` and `5`, both with
`episode_batch_size=10`, for 200 updates and seeds 7, 19 and 31. The dataset is
the verified `data/test` package; `--data-path` selects another package. Data
order and episode-level random draws are matched across both partitions.
`--solver native_bicgstab` selects the native GPU path instead of cuDSS.

Each run saves complete learning curves and first/final learner arrays in NPZ,
plus fixed held-out KPIs, source hashes and runtime metadata in `report.json`.
The first update is included in the curves but excluded from `learner_seconds`;
its compilation/execution latency is recorded separately. Held-out evaluation
uses the first three available test episodes, or all if fewer are available.
The timed loop includes profile reading and host dispatch, then synchronizes
the final outputs. It excludes evaluation and is not a kernel-only measurement.
These runs compare update equivalence, not paper-level algorithm rankings.
