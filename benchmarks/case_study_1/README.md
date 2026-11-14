# CS1: compiled learning throughput

This directory implements the EPyMARL transmission-scaling part of paper
Section 3.2. It does not yet implement the separate four-boundary continuous
IPPO study on HEMS and DistNetEnv. The restored comparison uses the historical
five-bin **discrete** battery task on GBnetwork and the current full-episode
SAGEflex IPPO interface.

## Run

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
learning curves. The separate four-boundary CS1 experiment is needed for that.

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

## GPU1 measurement on 2026-11-14

The local [comparison report](results/2026-11-14-gpu1-transnet-comparison/README.md)
selects nine SAGEflex GPU records and five corrected pi-model CPU records.
It identifies each original record and source campaign separately. The earlier
T-model CPU timings remain archived and are excluded from this comparison.
All eight input hashes match; 94 SAGEflex numerical source, configuration and
dependency files match both snapshots and the current production source.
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

Open `plot.ipynb`, select a saved `results.json`, and run its cells. It only
reads records and calls `plots.py`; it does not start an experiment. The
notebook exports vector PDF and PNG figures with compact typography, a muted
consistent palette, subplot labels, and no embedded captions. The top row is
process agent-transitions/s; the bottom row is warmed agent-transitions/s.
Compilation plus first-update costs are a separate figure. CPU references on
the environment sweep remain the fixed `B=10` baseline.
