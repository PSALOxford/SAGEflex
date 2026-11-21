# CS1: compiled learning throughput

This directory implements paper Section 3.2: six continuous-IPPO execution
boundaries and a separate discrete-IPPO transmission comparison with EPyMARL.
The main studies enter through `run.py`; `plot.ipynb` only reads saved records.

The supplementary direct-solver study uses `direct_training.py` with one JSON
job file. It compares full IPPO or GradMAP updates and held-out policies on
matched episodes. `direct_training_summary.py` reads its saved runs;
`direct_scale_results.py` reads the fixed 2026-11-21 campaign, including its
hardware IDs, time-limit records and source hashes. These summaries require
the original ignored experiment archives; they are not new training runs.

## Policy-environment placement and compilation boundaries

The user-selected GPU1 matrix is HEMS with 10 agents and DistNetEnv on IEEE123
with 100 agents. Both use `B = 10, 60, 120, 240, 480`, 96-step daily episodes,
independent two-layer 16-wide tanh policies, 10 PPO epochs, one minibatch and
seeds 42, 43 and 44. DistNetEnv uses explicit-Z Z-bus with native BiCGSTAB
implicit derivatives and fixed feeder load scale 0.2. The derivatives are not
used by IPPO. Network placement and profile assignment seeds stay 42.
The current environment constructor resolves its device capacity multiplier
to 1 for HEMS and 15 for IEEE123. These resolved parameters are recorded;
the six boundaries share the same multiplier within each environment.

```bash
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -m benchmarks.case_study_1.run \
  --study jit --jit-network ieee123 --jit-distnet-agents 100 \
  --jit-agents 10 --jit-batches 10,60,120,240,480 --jit-seeds 42,43,44 \
  --jit-updates 10 --jit-repetitions 3 --jit-ppo-epochs 10
```

- Host bridge runs policy/sampling and environment transitions as separate
  GPU programs. Each step materializes the flattened action array on host,
  transfers it back for the GPU environment, then materializes the next
  observation arrays on host and transfers them back for the GPU policy.
  Parameters, physical state, preloaded profiles and learning stay on GPU.
- Split GPU uses the same two compiled programs with Python orchestration,
  but passes JAX arrays directly without host materialization. Returning
  control to Python does not itself copy a JAX array to CPU.
- Step JIT compiles policy evaluation, action sampling and the environment
  transition together. The rollout loop is Python; reset, trajectory assembly,
  final values and learning are separately compiled. This is a compiled
  per-step baseline, not a JIT-free baseline.
- Rollout JIT compiles reset and the full `lax.scan` rollout together, followed
  by a separate compiled advantages/losses/gradient/Adam update.
- Update JIT uses the current complete IPPO update program.
- Whole Trainer JIT compiles the complete numerical trainer: all 10 updates
  and their metrics in one `lax.scan`. The other modes run those same 10
  updates with a Python trainer loop. Setup, I/O and checkpoint publication
  are outside every numerical program.

All six modes compute both policy and physics on GPU. Host bridge versus
Split GPU isolates the combined transfer, synchronization and host interface
cost. Split GPU versus Step JIT changes the policy-environment program
boundary while keeping data resident. The remaining boundaries measure
temporal and learner compilation. Host bridge is a constructed architecture
control; it does not describe every other framework's execution strategy.

Every timing repetition starts from the same initial learner state and replays
exactly the same 10-update training sequence. One full trainer is discarded as
warm-up; three measured repetitions follow. Thus 30 completed updates describe
executed work, not 30 sequential learning updates. Timing repetitions are not
additional training seeds. Statistics first average repetitions within each
seed, then report means and sample standard deviations across the three seeds.

The input package is copied from an explicitly selected verified real-data
package (`--jit-dataset`, default `data/distnet`). Complete training episodes
are shuffled only as episodes; samples inside each day remain chronological.
Held-out days are excluded. All profile reads, stacking and transfers happen
before timing. Per-step Host bridge transfers remain inside timing. The exact device fleet and
training/episode/assignment seeds are identical across boundaries for each environment and batch size.

`compile_seconds` sums explicit outer-program `lower().compile()` calls.
Program/shape preparation and the discarded warm-up are also recorded.
Tracing and lowering performed inside the timed `lower().compile()` calls
belong to `compile_seconds`; preceding `eval_shape` calls do not. This is
explicit outer-program compilation, not total process startup or all JAX
initialization. `program_preparation_seconds` encloses compilation and the
other preparation inside `compile_boundary`; it overlaps `compile_seconds`
and must not be added to it.
Steady timing synchronizes the complete final state and all update metrics
once per full trainer, then divides by its 10 complete updates. Host bridge
also synchronizes at its required per-step materializations; their cost is
included. Throughput is
**environment** transitions/s, `B * 96 / mean_update_seconds`.

The saved-only compilation export is reproducible from the repository root:

```bash
MPLBACKEND=Agg .venv/bin/python -m benchmarks.case_study_1.summarize_compilation
```

The current export covers all 180 completed jobs and 60 three-seed
configurations. It reports mean and sample standard deviation for compilation,
discarded 10-update warm-up, preload and the separate preparation windows.
Compilation means range from 4.78 to 8.27 seconds. Trainer JIT takes
5.01/5.42 seconds for HEMS and 5.97/6.11 seconds for IEEE123 at B=10/480.
The frozen export is in `records/2026-11-16-compilation-summary.{json,csv}`;
the regeneration output and figures are under
`results/2026-11-16-local-gpu-summary/`.

## Completed local GPU result index

`records/2026-11-16-local-gpu-overview.json` lists the immutable inputs, their
SHA256 hashes, hardware, interpretation limits and existing figure paths.
The studies use different workloads and timing windows; their numbers do not
form a shared speed ranking.

| Study | Saved result | Figures |
| --- | --- | --- |
| CS1, RTX A6000 GPU1 | 180 complete boundary jobs, three seeds | [JIT interaction](results/2026-11-16-local-gpu-summary/figures/jit_boundaries.png), [explicit compilation](results/2026-11-16-local-gpu-summary/figures/jit_compilation.png) |
| CS2, RTX PRO 5000 Blackwell GPU0 | 468 matrix entries: 438 complete, 20 outside dense-memory budget, 8 time-budget entries, 2 failures; 440 valid forward and 388 valid gradient records | [AD--FD differences](../case_study_2/results/figures/catalog_accuracy.png), [solver runtime](../case_study_2/results/figures/catalog_runtime.png), [batch gradient scaling](../case_study_2/results/figures/batch_gradient.png) |
| CS3, RTX A6000 GPU1 | 24 validation-tuning trials and 36 formal runs; saved-policy testing on 31 held-out days | [validation against samples](../case_study_3/results/figures/validation_samples.png), [recorded work time](../case_study_3/results/figures/validation_clock.png), [test tradeoffs](../case_study_3/results/figures/test_tradeoffs.png) |

In CS3, all nine IPPO runs select their initial policies. GradMAP-K80 reduces
test cost by about 31% against that selected baseline, but has higher
normalized violations than GradMA/K1; the coupled network still violates
transmission voltage on about 93.3% of active test transitions. These learning
results establish neither feasible control nor derivative accuracy.

Benchmark-local HEMS and DistNetEnv subclasses preserve successful physical costs and
mark failed power flow with a NaN raw global cost. This validity marker is
identical in all six modes and the public-reference checks; failed early
rollouts cannot produce a valid throughput point. An additional full-trainer
replay runs outside timing and records active/converged steps for every update
and environment. It must record 96 successful steps per row. A separate
ordinary public learner replay supplies the numerical reference for each
timed boundary; the diagnostic replay does not define numerical truth. These long-training float
differences are reported, including Adam state and same-program replay
variation; they are not a claim of bitwise or strict long-state equality.
Strict two-update full-state/metric regressions use B=2 and two PPO epochs
for HEMS/N10 and IEEE123/N100, and retain their original
rtol=3e-5/atol=3e-6. On GPU, explicit transfer guards reject both directions
in Host bridge and allow each device-resident mode to run without such
transfers. Recorded payload sizes describe action/observation array bytes,
not measured PCIe bus traffic. The initial full-10-update state criterion failed even
for identical public-program repetitions; those probe records are retained.
The ordinary public learner is the numeric reference; the instrumented
solver replay only certifies counts. Verification may be shared only
under a hash of the full scientific job, initial state, profiles and source;
performance timings are never reused.

Each boundary runs in a separate process with persistent compilation caching
disabled. Records include frozen numerical source, real input hashes, CPU/GPU,
RAM, affinity, profile identities, seed, full counts and actual timing samples.
GPU1 is an RTX A6000.
HEMS and DistNetEnv have different agent populations, so comparisons between
those environments also change agent count; the controlled JIT comparison is
within each environment.

## Transmission comparison

From the software root, the original command now works with the current
protocol. Select GPU1 for the requested RTX A6000 measurement:

```bash
CUDA_VISIBLE_DEVICES=1 bash benchmarks/epymarl/run_transnet_scaling.sh \
  --agents 10,100,300,500,1000 \
  --n-updates 30 --sageflex-updates 2 \
  --epymarl-timeout-sec 300 --sageflex-timeout-sec 600 \
  --fixed-agent 1000 --jax-envs 10,60,120,240,480 --data-size 32
```

The shell delegates to `run.py`. Its `main()` lists the experiment parameters.
All cases run afresh in separate processes. Results go into a timestamped
directory under `results/`; `--output-dir` selects another new directory.
`--input-dir` explicitly reuses a previously verified package and common case.
`--skip-epymarl`, `--skip-sageflex`, and `--skip-env-sweep` support focused runs.
For a small CPU check, select `--transmission-case case14 --linear-solver
native_gmres --jax-platform cpu` and reduce the populations and update counts.

The launcher uses the repository `.venv` without syncing it. Set
`SAGEFLEX_BENCH_PYTHON` to use another installed SAGEflex interpreter. EPyMARL
uses the existing `.cache/epymarl/conda-envs/epymarl/bin/python`; set
`EPYMARL_PYTHON` or `--epymarl-python` for another isolated installation. It
must contain the pinned EPyMARL requirements, pandapower, and Numba. The
ignored EPyMARL checkout and its documented wrapper patch remain unchanged.
The GPU path requires the installed CUDA 13/SpineAX/cuDSS extra. No solver
fallback or automatic environment installation occurs in the launcher.

## Experiment records

- Agent sweep: `N = 10, 100, 300, 500, 1000`, with `B = 10` for both frameworks.
- Environment sweep: `N = 1000`, with SAGEflex `B = 10, 60, 120, 240, 480`;
  the EPyMARL reference stays at `B = 10`.
- Every update resets and advances all **96 chronological quarter-hour
  transitions**. A `B = 480` update contains **46,080 environment transitions**.
  The historical constant-960-transitions/short-rollout protocol is not used.
- Identical points are executed once and referenced by both sweeps. The
  requested matrix contains nine SAGEflex jobs and five EPyMARL jobs.
- SAGEflex runs two measured updates after one discarded compile/warm-up update.
  EPyMARL runs up to 30 updates; its first completed update is excluded from
  the steady statistic. Record the different counts when interpreting startup
  amortization. This short timing run is not a learning-quality comparison.

`results.json` and `results.csv` identify every framework/population/batch
combination. Each job also has its input JSON, full log, atomic completed-update
progress, and final record. `metadata.json` records CPU/GPU models, selected GPU,
RAM, CPU affinity, Python/package versions, Git state, dataset hashes, and
the actual executed source snapshots. The EPyMARL snapshot has its own source
hashes and runtime package versions. A second SAGEflex snapshot is taken if
production code changes while the CPU references run; all GPU jobs then use
that latest frozen source. Later working-tree changes are reported explicitly.

## Scientific and timing boundaries

Both implementations use the same exported MATPOWER equations, meter placement,
synthetic tariffs/demand/solar, battery parameters, five action bins, constraint
coefficients, and complete-episode boundaries. Batteries connect cyclically to
non-slack positive-load buses sorted by base load. Controllable capacities and
powers scale as `10/N`; passive demand remains per-agent. Agents are distinct
decision makers and can share a bus. Network size is fixed within this command.

The dataset explicitly authors 32 copies of one periodic synthetic benchmark
day. These are not 32 independent real observations, and no held-out
generalization claim is made. The provider retains chronological train/test
membership and train-only observation ranges. Demand and solar are physical
passive devices in the current environment. A full 96-step fixed-action
regression compares independent battery states, local observations, costs,
constrained rewards, branch flows, and terminal behavior.

Both policies use independent two-layer, 16-wide ReLU networks. They remain
different IPPO implementations: SAGEflex uses GAE(lambda=0.95), a joint loss
and Adam epsilon=1e-5; EPyMARL uses five-step targets, a target critic and separate
actor/critic optimizers with Adam epsilon=1e-8. This comparison measures the
implemented systems. It does not isolate a causal JIT speed-up or assert equal
learning curves. The six-control experiment above separates interface residency and compilation boundaries within SAGEflex.

Pandapower uses ordinary flat-start NR with Numba; SAGEflex uses sparse NR
with the selected linear solver. Both use the recorded common case, iteration
cap, and numerical mismatch threshold. Pandapower's internal NR compares its
pu residual with the option named `tolerance_mva`; the numeric threshold is
not multiplied by the case baseMVA. Dynamic reactive demand is `0.2 * P`,
matching the current battery/demand/solar device specifications.
The pandapower reference uses `trafo_model="pi"` after `from_ppc`. The common
PPC already contains the equivalent pi branch parameters; applying the default
T model again changes GBnetwork's magnetizing branches. A separate GBnetwork
regression checks the rebuilt sparse admittance, beyond the small-case rollout.
Topology, initialization, precision, and numerical status must accompany timing.
The independent reference raises on a failed solve. The benchmark-local
SAGEflex environment makes failed physics invalidate the learning metrics;
such a case is not a successful throughput point.

Process throughput includes import, setup, discarded warm-up where applicable,
timed updates, diagnostics, and shutdown. Both exclude evaluation rollouts;
the EPyMARL timing wrapper explicitly disables its otherwise automatic initial
test episode. Steady update timing includes rollout/profile access and learning,
with full-output JAX synchronization. The first SAGEflex call is labeled
**compile plus first update**, not pure compiler time. Timeouts retain only
completed updates; incomplete rollout or optimizer work is never counted.
Failed cases have no valid speed-up. Timeout prefixes are shown separately
from completed curves.

### Archived system timing

The archived `scale_transnet.py` uses a different system comparison from the
complete-update steady statistic above. EPyMARL divides actual environment
steps by subprocess wall time, including startup and partial rollouts before
an optimizer update finishes. SAGEflex divides complete environment steps by
one post-warm-up training window, including its normal profile access and
logging. Its discarded compile/first update is recorded separately; adding
that cost gives the second, compilation-inclusive throughput.

The restored fields are `observed_env_transitions`, `archive_training_seconds`,
`archive_total_seconds`, `archive_env_transitions_per_second` and
`archive_total_env_transitions_per_second`. The EPyMARL environment writes a
cumulative successful-step count per worker, including across episode resets.
`completed_updates` and `completed_transitions` still describe complete learner
updates. A timeout can therefore have positive environment throughput and zero
complete learner updates; it does not provide a complete-update latency.

The archive also shortened the SAGEflex horizon to about `960 / B` steps and
did not separate automatic initial evaluation from environment-step counters.
The accepted current protocol keeps full 96-step training episodes and disables
evaluation in both systems. These are explicit differences from the archive.
Compilation means compile plus first update in the current learner, rather
than pure compiler time. The six-control JIT experiment remains separate.
Its public pandapower calls explicitly used `numba=False`, 10 Newton iterations
and a numeric tolerance of `1e-8`. The current prepared references use Numba and
the recorded common-case solver settings. They are optimized current-protocol
references, not reproductions of the archived CPU execution time.

The current CPU power-flow path also follows the separate CPU batch benchmark:
each persistent EPyMARL environment process prepares its pi-model admittance,
bus maps, options and flat initial voltage once, then calls `newtonpf` directly
for changing loads. It retains successful voltage, constraint and branch-flow
outputs without reusing the previous voltage as an initial guess. Full 96-step
paired regressions compare this path with public `runpp` on case14, case118 and
GBnetwork, including 1,000 agents on GBnetwork. Worker startup and preparation
remain in EPyMARL subprocess wall time, matching the archived timing window.

`--epymarl-envs` explicitly selects its persistent environment process count;
all BLAS/OpenMP pools and the Torch learner use one thread per process. This is
the process-pool parallelism used by the independent power-flow benchmark.
Worker PIDs are recorded to show reuse across rollouts and updates. Increasing
the environment batch changes steps per learner update to `96 * B`; throughput
normalizes by actual environment steps rather than treating update counts as
equal work.

The user-selected time limit matches the supplied archive command: EPyMARL
300 seconds per configuration, targeting 30 updates; SAGEflex 600 seconds.
Pass `--epymarl-timeout-sec` to select another budget explicitly.

### Ten versus one hundred CPU workers

`--study epymarl-workers --epymarl-workers 10,100` runs both CPU variants on
case14, case118 and GBnetwork, with 10, 100, 300, 500 and 1,000 agents. Each
process owns one retained prepared Newton model and one environment. The same
input package is shared across the two worker counts for each network.

Both variants use the same CPU affinity and run sequentially, with one
Torch/BLAS/OpenMP thread per process. Increasing workers also increases the
environment batch: a complete update contains 960 steps at B=10 and 9,600 at
B=100. This is worker-and-batch scaling, not equal-work update latency or a
learning-quality comparison. Compare actual environment transitions per second
under the same 300-second process budget, and retain complete update counts.
Worker PID histories and successful-step files show whether the same prepared
models serve multiple rollouts. Setup and preparation stay in EP process time.

```bash
CUDA_VISIBLE_DEVICES=1 taskset -c 12-111 .venv/bin/python \
  -m benchmarks.case_study_1.run --study epymarl-workers \
  --epymarl-workers 100,10 --transmission-cases case14,case118,GBnetwork \
  --agents 10,100,300,500,1000 --n-updates 30 --epymarl-timeout-sec 300 \
  --network-input-root benchmarks/case_study_1/results/2026-11-14-section32-gpu1/transmission-cpu \
  --output-dir benchmarks/case_study_1/results/2026-11-15-archive-timing-gpu1/worker-comparison
```

The command starts with 100 workers to verify the larger pool first. Each
worker/network campaign has its own source snapshot, job commands and records.
Without `--network-input-root`, the first variant prepares a package and the
second variant explicitly reuses it. CUDA is disabled in every EP worker.


## Transmission network-size matrix

Use `--study epymarl --transmission-cases case14,case118,GBnetwork` for the
14/118/2,224-bus agent-scaling comparison, with `N=10,100,300,500,1000` and
both implementations at `B=10`. Each network has its own input/source records.
`--skip-sageflex` runs only the CPU references; `--skip-epymarl` runs only GPU
cases. The GPU phase can explicitly reuse exact inputs with
`--network-input-root <cpu-campaign-directory>`. Set `--sageflex-updates 10`
for the new system comparison; EPyMARL retains its 30-update/300-second target.
Raw earlier GBnetwork records remain archived separately.

The GPU1 six-control jobs use CPU affinity 16–31. Concurrent CPU-only
EPyMARL references use separate cores 32–47; GPU0 work belongs to another
conversation. This task launches only one GPU1 worker at a time. Actual
invocations and hardware records accompany the results.

## Earlier GPU1 measurement on 2026-11-14

The local [comparison report](results/2026-11-14-gpu1-transnet-comparison/README.md)
selects nine SAGEflex GPU records and five corrected pi-model CPU records.
It identifies each original record and source campaign separately. The earlier
T-model CPU timings remain archived and are excluded from this comparison.
All eight input hashes match; 94 SAGEflex numerical source, configuration and
dependency files match both snapshots and the production source at that campaign date.
Raw results are local and ignored by Git.

On the RTX A6000, all requested SAGEflex points through `N=1000, B=240`
complete; `B=480` runs out of memory during its first execution. At `N=1000`,
the mean warmed update takes 0.583, 2.458, 4.796 and 9.547 seconds for
`B=10, 60, 120, 240`. Each update contains 96 steps per environment.
The CPU reference completes 20, 7, 2, 1 and 0 updates within its separate
300-second budgets for `N=10, 100, 300, 500, 1000`. The last point has no
valid reference throughput or speed-up ratio.

Accuracy coverage includes the full 96-step case14 regression and a separate
identical-action **single-step** GBnetwork probe at `N=10` and `N=1000` in
the actual CPU/GPU runtimes. The latter's maximum observation difference is
1.43e-6; its battery energy and maximum branch MVA agree exactly. Raw arrays,
probe source, logs, hashes and reproduction commands accompany the report.

## Plot

Open `plot.ipynb` and run its cells. It reads the compact research record
`records/2026-11-15-agent-env-boundaries-gpu1.json`; plotting does not load
training profiles, construct environments or run a learner. Raw inputs,
frozen source, states and logs remain local under `results/`. The compact
record retains timing samples, source/input hashes, hardware, work counts,
interface payload sizes and numerical-validation scope.

The notebook exports `jit_boundaries.pdf/png`, `jit_compilation.pdf/png`,
`epymarl_workers.pdf/png` and `archive_transnet_scaling.pdf/png` under
`results/2026-11-15-figure3-axis-labels/figures`. The six JIT legend entries
form one horizontal row. The JIT panels share x axes by
column, label the bottom axes `Number of parallel envs`, and use `Env steps / s`
for throughput. Figure 3 uses `Number of agents` and `Env steps / s`.
The current JIT curves
use 180 new jobs from one frozen source. The earlier 120 JIT records remain
under `historical_jit_records` and are not pooled into the new means. The
36 CPU and 22 GPU transmission records are unchanged.

The six-control curves show means and sample standard deviations across
three seeds, after averaging three timing replays within each seed. Each
seed's throughput is derived from its mean update time. The paired table
keeps Host/Split, Split/Step and temporal/learner boundary ratios; it stores
both ratios of mean update times and individual paired seed ratios. Logical
payload bytes describe arrays, not measured PCIe traffic. The Host/Split
comparison includes copying, required synchronization and host-interface work.
The local `jit_boundary_speedups.csv` retains all 70 matched comparisons.

CPU curves use ordinary circles for 10 workers and hollow squares for 100.
Their throughput counts successful physical steps over actual process time,
including startup and unfinished learner updates. The EPyMARL comparison
figures have one row. Network panels annotate GPU/CPU environment-throughput
ratios at 3000 agents against each CPU worker count. Complete learner-update
counts remain in the displayed tables and records; a positive physical-step
rate does not imply a completed update. Both CPU variants have the same
100-logical-CPU allocation, but changing workers also changes B and work per
update from 960 to 9600 steps. GPU system curves use the whole post-warm-up
training window. Failed GPU allocations have no throughput value.

The population sweep reaches 3000 agents; the GBnetwork batch sweep stays at
1000. All 44 original GPU/CPU pairings, including null allocation-failure
results, remain in the bundle and in
`results/2026-11-15-agents3000-gpu1/gpu_cpu_speedups.csv`.

All CS1 figures use Times New Roman, including mathematical text. Install
the actual font before plotting. The original
`results/2026-11-15-agents3000-gpu1/font_manifest.json` records the four face
hashes and source package; font binaries are not versioned. Use a fresh
Matplotlib cache after installation. Exported PDF font tables must contain
embedded Times New Roman faces.

The local [GPU interaction report](results/2026-11-15-agent-env-boundaries-gpu1/README.md)
contains all current JIT values and scope. The
[system report](results/2026-11-15-agents3000-gpu1/README.md) retains the
separate transmission measurements. Run the focused scientific checks with:

```bash
JAX_PLATFORMS=cpu uv run --no-sync pytest \
  benchmarks/case_study_1/test_jit_boundaries.py \
  benchmarks/case_study_1/test_transnet_scaling.py -q
```

The numerical tests also run on GPU. The GPU run checks both explicit transfer
directions: every resident mode completes with transfers forbidden, and Host
bridge raises the expected JAX runtime error.
