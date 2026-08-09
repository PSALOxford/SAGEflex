# Architecture baselines

These measurements guard architectural work against hidden import, compilation,
throughput, or memory regressions. They are reproducibility records, not a
hardware leaderboard.

Each JSON bundle conforms to `baseline.schema.json`. Historical v0.1 records
remain valid under their frozen contract. New v0.2 runtime records additionally
require the exact core and accelerator package versions, lockfile identity and
deviations, JAX platform and sole visible device, compilation and allocator
environment, source commit, tracked config, portable dataset identity, validated
run identity, machine, canonical replay command, and a canonical SHA over a
privacy-sanitized copy of the RunBundle core evidence plus benchmark-only timing
and memory evidence. The host name is omitted and the dataset's local path is
stored relative to the repository; identity-bearing scientific content is
unchanged. This makes a record self-consistent and reconstructable; it is not a
signed or externally attested result. Separate metrics cover:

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
uv run --isolated --locked python \
  benchmarks/architecture/benchmark_runtime.py import \
  --label "SAGEflex cold import" \
  --output /tmp/sageflex-import.json
```

Measure the current HEMS training script in the benchmark process so JAX
allocator statistics can be read before that process exits:

```bash
CUDA_VISIBLE_DEVICES=0 CUDA_CACHE_DISABLE=1 \
JAX_ENABLE_COMPILATION_CACHE=false \
uv run --isolated --locked --extra cuda12 python \
  benchmarks/architecture/benchmark_runtime.py runtime \
  --accelerator cuda12 \
  --profile-cache-state cold \
  --label "GPU HEMS, 500 updates" \
  --output benchmarks/architecture/baselines/phase7-gpu-hems.json \
  conf/hems/ippo.py
```

The runtime command forwards training output to stderr and writes only JSON to
stdout and `--output`. It reads the actual batch size, environment steps per
update, completed update count, and sample count from the validated run bundle,
so throughput cannot be inflated by separate hand-entered workload counts. It
captures exact `compact_bytes` and `episode_batch_bytes` directly from the episode provider;
it does not reverse rounded MiB text from the log.

The compile timer starts after the first Grain batch is fetched and includes
its transfer plus the first compiled update. Steady time includes later Grain
batch retrieval, transfer, and learner execution, but excludes validation and
artifact publication. Wall time includes data/environment construction,
compilation, training, validation, and local artifact writes; outer `uv`
environment setup is outside the benchmark process.

Peak RSS uses the POSIX `resource` API and is normalized to KiB on Linux and
macOS. GPU memory comes from the sole visible JAX device's `memory_stats()`
after the training run. If the backend does not expose `peak_bytes_in_use`,
`peak_bytes_reserved`, and `bytes_limit`, the JSON marks the metric
`unavailable` with a reason instead of inventing a value.

For a CPU smoke run, set `JAX_PLATFORMS=cpu` and use the one-update smoke config:

```bash
JAX_ENABLE_COMPILATION_CACHE=false JAX_PLATFORMS=cpu \
uv run --isolated --locked python \
  benchmarks/architecture/benchmark_runtime.py runtime \
  --accelerator cpu \
  --profile-cache-state cold \
  --label "CPU HEMS smoke" \
  --output benchmarks/architecture/baselines/phase7-cpu-hems.json \
  conf/hems/ippo_smoke_2node.py
```

The runtime recorder fails before training unless the checkout is clean, the
config is tracked by that commit, the output is under the baseline directory,
`tracking_mode` is `disabled`, every required manifest/CSV source is a regular
file tracked by the same commit, the dataset digest matches those committed
bytes, source callables are reconstructable, and the sole JAX device has
`id=0` and `process_index=0`. It also rejects `PYTHONPATH`, persistent caches,
external PJRT or `LD_`/`DYLD_` dynamic-loader overrides, and unknown controls
under the guarded JAX, XLA, CUDA, PJRT, BLAS/threading, NVIDIA, cuDNN, NCCL,
ROCm/HIP, and TensorFlow runtime prefixes. CUDA replay includes its required
project extra explicitly. Canonical commands clear every known captured and
forbidden runtime variable before replaying the recorded values; the preflight
rejects any additional guarded variable.

`--profile-cache-state cold` redirects the OS user cache to a fresh temporary
directory before importing SAGEflex. The benchmark requires
`profile_cache_hit=false`, includes CSV validation and cache publication in wall
time, removes only its temporary directory, and never reads or deletes the
user's persistent profile cache.

Each measured record must start in a clean worktree. To collect multiple records
for one table, use separate clean worktrees at the same commit and copy their
JSON files to the same repository-relative baseline paths before rendering.

After recording clean v0.2 CPU and GPU runs, generate the benchmark table and its
verbatim replay commands directly from the JSON argument vectors:

```bash
uv run --isolated --locked python \
  benchmarks/architecture/render_benchmark_docs.py \
  benchmarks/architecture/baselines/<cpu-record>.json \
  benchmarks/architecture/baselines/<gpu-record>.json \
  --output docs/benchmarks.md
```

The renderer rejects v0.1 input, dirty evidence, mixed commits or lockfiles,
lockfile deviations, non-canonical commands, evidence/config paths outside the
repository, and hashes that disagree with the tracked lock, config, manifest,
or required CSV files. It re-derives displayed workload and metrics from the
hash-bound RunBundle evidence instead of trusting the top-level readable
copies. Historical records are not rewritten with versions that they did not
capture.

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
typed-network, and nested-network-state contract lives in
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
HEMS `ResolvedProfilePlan` and exact-target gather, and `CopperPlateNetwork`
step/scan costs. It reports logical host-to-device bytes and transfer counts
from explicit `device_put` calls. Compiler buffer sizes come from JAX memory
analysis; allocator peaks are marked unavailable when the backend does not
expose them.

The `performance evidence` workflow runs the quick and acceptance component
sizes on relevant pull requests and `main` updates, and once a week even when
the source is unchanged. `continuous_performance.py` checks the paired JSON
records, exact state-payload scaling, callback-free compiled paths, compact
profile layout, and the full HEMS update shape. It retains compilation time,
steady-state throughput, compiled-memory analysis, and a one-update CPU runtime
record as CI artifacts for 30 days. The automatic CPU job also executes all six
A/D/B scaling cases once, so changes to the scaling runner cannot rely only on
the manually dispatched GPU job.

Pull requests also measure the acceptance workload in interleaved
base/head/head/base processes on one runner. `compare_performance.py` fails only
when both paired measurements show throughput below 75% of base or effective
compiled memory above 120% of base. A one-off threshold crossing is reported as
inconclusive and does not block the pull request; JIT time is recorded but is
not gated on a shared runner. Failed checks still upload their raw JSON.

Shared CI runners are not stable reference machines, so the workflow rejects
structurally invalid measurements but does not gate on one absolute wall-time
threshold. Release or paper claims continue to use the clean, hardware-labelled
reference procedure above; CI artifacts reveal trends that should trigger a
controlled rerun on the same hardware.

The manual GPU job uses a self-hosted runner labelled `gpu` to measure six HEMS
endpoints. Each pair changes exactly one dimension: agents `A=1→8` at
`D=32, B=16`; passive demand devices `D=4→32` at `A=1, B=16`; or episode batch
`B=1→64` at `A=1, D=32`. Every case keeps `T=32` and compiles the real shared
profile-plan gather, device-to-agent aggregation, and `CopperPlateNetwork` scan.
Compact inputs are `float32 (B, P_group=1, T)`; gathered tariffs and demand are
exact-size `float32 (A,)` and `float32 (D,)` values at each step.

The GPU scaling report excludes synthetic profile construction, profile-plan
resolution, and host-to-device transfer from each timed case. Lowering and
compilation are reported separately and excluded from steady-state time. The
steady timer covers only the compiled profile gather, device-to-agent
aggregation, and network scan; it includes neither learner training nor policy
evaluation. Throughput uses `environment_step` as its work-item unit, so each
case contains exactly `B × T` work items. The component and PR-comparison
reports carry the same explicit
data-loading, compilation, training, and evaluation inclusion fields.
Reference GPU scaling also requires a clean checkout, the locked numerical
runtime, one visible CUDA device, and the same guarded environment preflight as
the end-to-end benchmark recorder.

### Checked-in GPU scaling evidence

`scaling/2026-08-02-phase7-gpu-hems.json` records 20 steady executions per
endpoint from clean commit `1e6f278` on one NVIDIA RTX A6000 with driver
610.43.02. All six compiled paths contain one `scan`, the profile `gather`, the
device-to-agent `scatter-add`, and no host callback. Effective compiled memory
below is argument + output + temporary − alias bytes; the process-wide JAX
allocator peak was 16,829,184 bytes.

| Scaled axis | Low → high endpoint | JIT seconds | Environment steps/s | Effective bytes |
|---|---|---:|---:|---:|
| Agents | `A=1→8`, `D=32, B=16` | 0.257 → 0.245 | 1,076,214 → 746,171 | 24,192 → 26,240 |
| Devices | `D=4→32`, `A=1, B=16` | 0.146 → 0.146 | 1,074,381 → 1,036,540 | 24,192 → 24,192 |
| Episode batch | `B=1→64`, `A=1, D=32` | 0.116 → 0.242 | 40,529 → 4,244,624 | 1,952 → 93,312 |

These are controlled reference measurements, not universal performance
guarantees. In particular, batch scaling changes accelerator occupancy while
agent and device scaling change the work performed by each environment step.

Run the same matrix directly on one visible GPU:

```bash
CUDA_VISIBLE_DEVICES=0 CUDA_CACHE_DISABLE=1 \
JAX_ENABLE_COMPILATION_CACHE=false \
uv run --locked --extra cuda12 python -m \
  benchmarks.architecture.hems_scaling \
  --accelerator cuda12 \
  --iterations 20 \
  --output /tmp/hems-scaling-gpu.json
```

Run a quick structural CPU check with:

```bash
JAX_PLATFORMS=cpu uv run python -m \
  benchmarks.architecture.phase3_components --quick --iterations 1
```

Omit `--quick` for the acceptance-sized component workload. Its copper-plate
scan reads the Phase 0 full HEMS update shape `(B=500, T=96, A=3)` from the
checked-in runtime artifact rather than duplicating those dimensions. Component
numbers explain where time and memory go, but they do not replace a clean-clone
CPU smoke and GPU `conf/hems/ippo.py` run through `benchmark_runtime.py`. Output
conforms to `phase3_components.schema.json`.
