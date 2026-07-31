# Architecture baselines

These measurements guard architectural work against hidden import, compilation,
throughput, or memory regressions. They are reproducibility records, not a
hardware leaderboard.

Each JSON bundle conforms to `baseline.schema.json` and records the source
commit, dirty-worktree state, machine, exact command, and separate metrics for:

- cold import time and peak resident set size (RSS);
- JIT compilation and steady-state training time;
- environment-step throughput;
- compact host profiles and one accelerator episode batch; and
- JAX allocator peak memory, when the active backend reports it reliably.

Runtime tensors counted by the provider are `float32`. Compact data has logical
shape `(P_group, T_total)` per signal; one accelerator batch has shape
`(B, P_group, T)` per signal. The byte totals sum all profile groups and signals
without expanding shared profiles to every configured device.

## Run the benchmark

Measure a cold import in a fresh child process:

```bash
uv run python benchmarks/architecture/benchmark_runtime.py import \
  --output /tmp/sageflex-import.json
```

Measure the current HEMS training script in the benchmark process so JAX
allocator statistics can be read before that process exits:

```bash
CUDA_VISIBLE_DEVICES=0 uv run python \
  benchmarks/architecture/benchmark_runtime.py runtime \
  --output /tmp/sageflex-hems.json \
  src/train.py --config conf/ippo_hems.py
```

The runtime command forwards training output to stderr and writes only JSON to
stdout (and to `--output`, when supplied). It reads the actual batch size,
environment steps per update, and update count printed by the IPPO trainer, so
throughput cannot be inflated by separate hand-entered workload counts. It
captures exact
`compact_bytes` and `episode_batch_bytes` directly from the episode provider;
it does not reverse rounded MiB text from the log.

Peak RSS uses the POSIX `resource` API and is normalized to KiB on Linux and
macOS. GPU memory comes from `jax.devices()[index].memory_stats()` after the
training run. If the backend does not expose `peak_bytes_in_use`,
`peak_bytes_reserved`, and `bytes_limit`, the JSON marks the metric
`unavailable` with a reason instead of inventing a value.

For a CPU smoke run, set `JAX_PLATFORMS=cpu` and use the one-update smoke config:

```bash
JAX_PLATFORMS=cpu uv run python \
  benchmarks/architecture/benchmark_runtime.py runtime \
  --output /tmp/sageflex-cpu-smoke.json \
  src/train.py --config conf/ippo_hems_smoke_2node.py
```

Run from a clean checkout when producing a release baseline. A dirty record is
valid for development archaeology, but it cannot identify all measured source
from the commit hash alone.

## Checked-in baseline

`baselines/2026-07-31-current.json` records the Phase 0 cold import, full GPU
HEMS run, and CPU smoke run. The runtime records were produced in-process so
JAX allocator peaks are populated whenever the active backend exposes them.

`baselines/2026-07-31-phase1-import.json` records the clean-clone import after
the public entry-surface migration. The dependency contract in
`tests/unit/test_public_api.py` is the hard gate; the recorded time and RSS are
reference-machine evidence for the Phase 1 budget.

`baselines/2026-07-31-phase2-runtime.json` records the clean-clone CPU smoke
and 500-update GPU run after the explicit environment-protocol migration. The
GPU record also reports its relative JIT, steady-state, throughput, and peak
allocation changes from the Phase 0 record.

`contracts/phase0_shape_signatures.json` freezes the two-agent HEMS and IEEE13
distribution-network reset/state/step shapes before the environment protocol
migration. It remains historical evidence. The accepted `EnvState + TimeStep`
shapes live separately in `contracts/phase2_shape_signatures.json` and are
checked against the current runtime.
