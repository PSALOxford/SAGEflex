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

`baselines/2026-08-01-phase3-runtime.json` records the clean-worktree CPU smoke
and 500-update GPU HEMS run after the exact profile, typed device, and typed
network migrations. The GPU run measured 9.91 seconds JIT, 28.69 seconds
steady state, 836,528.41 environment steps/second, and 121,893,632 bytes peak
device allocation. It passes the Phase 0 five-percent acceptance gate. Relative
to Phase 2 these changed by -4.07%, -8.66%, +9.48%, and +1.46%, respectively,
so the incremental comparison also passes. The one-update CPU run is a
correctness smoke; its two-decimal trainer timing is not treated as a
representative latency gate.

`baselines/2026-08-01-phase4-runtime.json` records the clean-worktree
500-update GPU HEMS run after the unified learner/policy migration. It measured
10.06 seconds JIT, 27.35 seconds steady state, 877,513.71 environment
steps/second, and 94,372,352 bytes peak device allocation. Host compact data
and the accelerator episode batch remain 15,360 and 960,000 bytes. The record
passes the Phase 0 five-percent gate.

`algorithms/2026-08-01-phase4-parity.json` compares two IPPO and primal-dual
updates against the Phase 3 implementation from identical Grain batches,
parameters, optimiser state, RNG, and dual multipliers. Every parameter,
optimiser, RNG, multiplier, and metric leaf is exactly equal; the recorded
maximum absolute and relative errors are both zero.

`components/2026-08-01-phase3-gpu.json` records the acceptance-sized state,
profile, and copper-plate component workload from the same clean source commit.
Its backend scan uses the artifact-derived `(B=500, T=96, A=3)` shape and
reports `matches_phase0_update_shape=true`.

`contracts/phase0_shape_signatures.json` freezes the two-agent HEMS and IEEE13
distribution-network shapes before the environment-protocol migration.
`contracts/phase2_shape_signatures.json` records the accepted `EnvState +
TimeStep` migration and remains historical evidence. The current profile-plan,
typed-backend, and nested-network-state contract lives in
`contracts/phase3_shape_signatures.json` and is checked against the runtime by
`tests/unit/envs/test_phase3_shape_signatures.py`.

## Device-state layout spike

`state_layout_spike.py` is a standalone Phase 3 architecture experiment. It
steps one degrading-battery batch and one three-layer thermal-store batch under
three state representations, then reports recursive JAXPR counts, state-tree
bytes and paths, compile time, execution time, and compiled memory analysis.
It does not register the example devices in the production environment.

Run candidates in separate processes so their compile measurements do not
share an in-process compiler cache:

```bash
for candidate in typed_tuple frozen_tree arrays_plus_extensions; do
  JAX_PLATFORMS=cpu uv run python \
    benchmarks/architecture/state_layout_spike.py "$candidate"
done
```

The accepted comparison is recorded in
`state_layout/2026-07-31-cpu.json`, and the decision is explained by
`docs/architecture/adr/002-device-state-layout.md`.

## Phase 3 component benchmark

`phase3_components.py` measures the accepted frozen state-tree spike, the real
HEMS `ResolvedProfilePlan` and exact-target gather, and `CopperPlateBackend`
step/scan costs. It reports logical host-to-device bytes and transfer counts
from explicit `device_put` calls. Compiler buffer sizes come from JAX memory
analysis; allocator peaks are marked unavailable when the backend does not
expose them.

Run a quick structural CPU check with:

```bash
JAX_PLATFORMS=cpu uv run python -m \
  benchmarks.architecture.phase3_components --quick --iterations 1
```

Omit `--quick` for the acceptance-sized component workload. Its copper-plate
scan reads the Phase 0 full HEMS update shape `(B=500, T=96, A=3)` from the
checked-in runtime artifact rather than duplicating those dimensions. Component
numbers explain where time and memory go, but they do not replace a clean-clone
CPU smoke and GPU `conf/ippo_hems.py` run through `benchmark_runtime.py`. Output
conforms to `phase3_components.schema.json`.
