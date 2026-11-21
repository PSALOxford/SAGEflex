# CS2: sparse power-flow accuracy and scaling

## Archived forward comparisons

The original export contains two appendix tables: distribution with OpenDSS
and transmission with pandapower. They cover all 73 networks at B=1/100, with
explicit external W=1/100, SAGEflex cuDSS GPU, native GPU and CPU direct rows.
Native GPU uses dense Z-bus for distribution and GMRES for transmission;
CPU direct uses KLU. The only reported
metrics are median forward time, speedup against the same network/batch's
100-worker external baseline, and converged scenarios out of B.

The later `--native-direct` option adds measured JAX sparse-LU CPU/GPU rows
from a supplied summary. Distribution labels distinguish explicit Z from
implicit Y; solver labels do not change the saved measurements.

The supplementary `joint_direct.py`, `joint_reference.py` and `joint_tables.py`
measure or summarize complete forward-and-gradient calls on the archived
heterogeneous inputs. They require the ignored `records/2026-11-16-primary-matched`
catalog and the source/reference files named in it; `joint_tables.py` also reads
`records/2026-11-16-forward-only/comparison.json`. Saved manifests can contain
absolute paths from the original checkout. Restore that archive layout before
running these scripts; a fresh clone alone does not contain the raw inputs.
Keep archived source hashes and numerical results unchanged when updating code.

```bash
python -m benchmarks.case_study_2.forward_comparison \
  --extension benchmarks/case_study_2/records/2026-11-16-native-direct/extension/summary.json \
  --output benchmarks/case_study_2/records/2026-11-16-native-direct/paper
```

This exporter reads immutable primary measurements and uses the nominal
records only for network sizes. It does not solve a network. The CPU1 ratio
is t_CPU100/t_CPU1, and the CPU100 ratio is 1. Incomplete or independently
unmatched batches keep their times and convergence counts with no ratio.
The IEEE8500 x100 ratios carry an asterisk: its original CPU model was not
captured, so these are observed timing ratios, not controlled hardware
comparisons. Original qualified ratios remain unchanged in the source
measurements. Nominal-point, derivative, H100 and additional batch-sweep
records below are separate benchmark evidence, not rows in this forward-only export.

The extension reuses 138 complete CPU KLU measurement records on the exact
saved heterogeneous inputs. Additional native GPU runs use GPU0 and four
host CPU cores; missing CPU direct runs use one CPU core and one native
library thread. It launches no new external CPU workers. Partial convergence
ratios remain blank: the old aggregate counts and full-batch wall times do
not provide timings for an exact jointly converged subset. The five-call
per-scenario masks from new runs remain available as evidence, without
turning them into an unmeasured subset speedup. Dense matrices above the
existing 32 GiB study budget and actual failed measurements keep unavailable
entries rather than zero timings or invented convergence counts.

PEGASE9241 native GPU at B=100 and hundred-copy IEEE8500 CPU direct at B=100
use predeclared independent processes. These points retain the same frozen
source, inputs, numerical settings, one warm-up and five timed calls. Their
records use only the independent measurements; earlier incomplete attempts
remain historical evidence. The frozen extension includes their jobs,
operators and actual exit statuses. No timing prefixes are combined.

Run `run.py` with a driver Python containing `nvidia-ml-py`; workers use the
explicit `--python` interpreter, defaulting to the software `.venv`. On this
host the configured system Python provides NVML. All numerical source and
network resources are frozen before execution. Production code is unchanged.

```bash
python benchmarks/case_study_2/run.py --gpu 0 \
  --batch-sizes 1 10 30 100 300 --warmups 3 --repeats 30 \
  --native-adjoint-tolerance 1e-8 --native-adjoint-regularization 0 \
  --output benchmarks/case_study_2/results/cs2-gpu0
```

The catalog contains45 ABC feeders, IEEE8500 and its10/100-copy shared-source
extensions, and the25 transmission networks named in paper Section3.3.
All networks run at B=1. Eleven representative networks, including all three
compact cases and both large transmission cases, also run intermediate batches
through B=300. Distribution compares dense CPU/GPU with sparse CPU KLU/GPU
cuDSS. Transmission compares CPU KLU and GPU cuDSS/GMRES/BiCGSTAB.

Each point is a fresh process. Models and independent references are prepared
outside timing. Three warmups and30 timed calls synchronize the complete
public output, including during value-and-gradient execution. Input batches
contain identical nominal points and independent solver states. This measures
fixed-topology factor reuse, not per-load random robustness. PF and gradient
validity are separate. Native approximate backward rules are not the same
accuracy control as complete direct adjoints. Directional finite differences
use step1e-3 and scaled tolerance5e-3; no adjoint-residual certificate is claimed.
The main result is the numerical difference: each point saves AD, FD, signed,
absolute and relative differences, including the external reference where
available. Additional internal FD steps1e-2/1e-4 expose finite-difference
stability; truncation, forward stopping and float32 public-output rounding can
all contribute to the observed differences. Pass flags are secondary.
At the user's request, the formal run tightens native backward tolerance to
1e-8 and removes its diagonal regularization. This is a benchmark setting;
production defaults remain1e-2/1e-5. Default and strict pilot records stay
separate. CPU direct and cuDSS errors are reported alongside native errors.

ABC OpenDSS comparisons use admittance-equivalent PQ circuits with controls
off. Transmission uses one consistent internal pandapower model and an explicit
bus mapping; ordinary NR has a100-update cap and1e-8pu tolerance. Compact8500
uses the frozen original-conductor OpenDSS nominal reference at load scale.2;
its replicated networks have a shared source reactor Z/N. Their check is base
reference/copy equivalence, not an independently solved large OpenDSS circuit.
Only the JAX internal directional check is available for compact gradients.

Memory records include the JAX allocator lifetime peak and process RSS lifetime
peak. NVML samples per-process GPU reserved memory at0.1s, including external
cuDSS/CUDA allocations. Sampling can miss short peaks. The gradient-stage
allocator peak includes earlier PF/setup allocations. These are not separate
exact algorithm working-set measurements. Dense matrices above the explicit
32GiB study budget are excluded on both platforms, with theoretical storage
recorded; this does not assert that a larger CPU allocation is impossible.
Other failures, OOM and time budgets remain visible without retries/fallbacks.
Reports save the forward stage before gradient compilation, preserving valid
PF measurements if the later gradient fails.

GPU0 is the local RTX PRO5000 Blackwell. GPU1 and cloud GPUs are not used.
H100 results remain unmeasured. The completed 468-point nominal campaign has
438 finished jobs, 20 dense-budget exclusions, eight time-budget outcomes
and two failures. There are 440 valid forward stages and 388 valid gradient
stages. Raw runs are ignored; immutable publication records are under
`records/2026-11-15-gpu0/`, and `plot.ipynb` reads saved measurements only.

## Heterogeneous batches and persistent CPU references

`parallel.py`, `batch_cases.py` and `batch_references.py` now own the former
`pf_benchmark` implementation. The former module paths only forward to these
owners; they contain no second case builder, solver or pool implementation.
The nominal-point/gradient matrix above and this heterogeneous forward-only
matrix answer different questions and retain separate records.

```bash
# CPU-only comparison: one versus 100 persistent OpenDSS workers.
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 SPARSAX_NUM_THREADS=1 \
  .venv/bin/python -m benchmarks.case_study_2.parallel distribution \
  --case ieee13 --solver sparsax_klu --batch-sizes 1 10 50 100 300 1000 \
  --workers 1 100 --warmups 1 --repeats 5 --output /tmp/cs2-ieee13-workers

# Prepared pandapower Newton models, with the same worker protocol.
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 SPARSAX_NUM_THREADS=1 \
  .venv/bin/python -m benchmarks.case_study_2.parallel transmission \
  --case case118 --solver sparsax_klu --batch-sizes 1 10 50 100 300 500 1000 \
  --workers 1 100 --warmups 1 --repeats 5 --output /tmp/cs2-case118-workers
```

Each scenario independently scales every load by a seeded uniform multiplier
in [0.8,1.2], with the same multiplier for its P and Q. Smaller batches reuse
the prefix of the largest batch. Exact multipliers are saved in `inputs.npz`.
Distribution perturbs nonzero wye/delta phase loads; transmission perturbs
source load rows before bus aggregation. The original ABC OpenDSS adapter
solves an admittance-equivalent PQ circuit with controls disabled. Compact
IEEE8500 uses the physical-SI adapter and prepared-fork protocol described
under "Complete external-reference catalogue" below.
Pandapower defaults to retained `newtonpf` models with
flat starts; `--reference public` separately measures public `runpp`.

The batch B counts independent physical scenarios, and W counts persistent
worker processes, each with one BLAS/OpenMP/Numba thread. Every worker owns
one initialized, warmed reference model. `pool_setup_seconds` includes all
worker startup and initialization, and is outside steady timing. One pool is
retained across all B values and timed repetitions. Each batch dispatches
min(B,W) contiguous chunks, so small B does not use all 100 workers. Every
solve resets its voltage initialization; persistent matrices are not voltage
warm starts. CPU batch timing includes load assignment, dispatch, solving,
voltage extraction, IPC, result concatenation and synchronization. Throughput
is B divided by batch wall time. JAX timing synchronizes complete public
outputs with device-resident inputs; compilation and transfers are separate.
Ratios require converged scenarios and voltage agreement within 2e-5 pu.

The 2026-11-16 CPU1/100 campaign replays the frozen core from commit
`f104f02c212d44c7ec0e891de0d85d914207f767`, matching every core and network-file
hash in the earlier cuDSS records. The moved harness preserves its equations
and pool implementation. Dependency versions and exact per-load multipliers
also match. New CPU/KLU timings are medians of five calls; retained GPU timings
are the original single calls. These are different measurement sessions with
explicit provenance. New CPU references are checked against frozen-core CPU
KLU; the historical GPU was checked against the same external reference.
No GPU is rerun in this CPU extension. Raw reports, multipliers, process
start/end records and paired exports live in
`records/2026-11-16-persistent-cpu/`.

Generate the publication figure only from those saved records:

```bash
MPLBACKEND=Agg .venv/bin/python -m benchmarks.case_study_2.parallel_plots
```

For a separate cloud campaign, select the required backends explicitly with
`--configurations sparse_gpu cudss_gpu` and set host affinity with
`--gpu-cpus` / `--cpu-cpus` to the allocation on that machine. These options
do not change or restart the frozen local GPU0 campaign. Its exact worker,
launcher and resource hashes remain in its saved metadata.

## Complete external-reference catalogue

The catalogue contains 45 ABC distribution networks, three compact IEEE8500
networks, and 25 transmission networks. `catalog_parallel.py` measures one
network at a time with one and 100 persistent workers. Its first pass uses
`B=1,100`; the separate extension uses `B=10,50,300,500,1000`. A coverage pass
does not imply that the seven-batch target is complete. Every requested
network keeps its own status, failures, raw timings and input multipliers.

```bash
.venv/bin/python -m benchmarks.case_study_2.catalog_parallel \
  --output /tmp/cs2-external-catalogue --cpu-affinity 0-99 \
  --pool-memory-budget-gib 180 --repeats 5 --coverage-only
```

Compact references use physical-SI admittance equivalents with their original
conductor graph and source phasors. Their explicit `prepared-fork` mode starts
a separate JAX-free, single-threaded CPU coordinator, prepares one OpenDSS
context, then forks independent workers. Copy-on-write shares model geometry;
each worker retains its own load assignments and solver state. The default
`spawn` protocol for the original catalogue is unchanged. Both worker counts
use the same start method in a comparison.

```bash
.venv/bin/python -m benchmarks.case_study_2.catalog_parallel \
  --output /tmp/cs2-compact-coverage --cpu-affinity 0-99 \
  --cases ieee8500 ieee8500_multi_10 ieee8500_multi_100 --include-compact \
  --reference-start-method prepared-fork --oracle-batch-size 1 \
  --coverage-only --repeats 5
```

`--oracle-batch-size` changes only the timing-external CPU-KLU validation:
independent scenarios are checked in bounded batches, with a complete network
in every solve. It stores one deterministic voltage oracle per input prefix.
It does not measure full-batch KLU performance; KLU times and CPU/KLU speedups
are null. The timed external CPU batch still includes full dispatch, load
assignment, solves, voltage extraction, return and concatenation.

If the KLU oracle fails, `parallel.py --reference-only` explicitly measures
the external solver arm with its real convergence and finite-voltage status.
Unavailable differences, matching and CPU/JAX ratios stay null. It does not
convert the failed oracle record into a successful comparison.

`--retain-coverage NETWORK REPORT INPUTS` reuses explicitly named completed
coverage without repeating its timings. The retained report keeps its actual
execution-source provenance. The largest compact canonical `B=1,100` run is
preserved in `results/2026-11-16-compact-opendss/`; its earlier executed
coordinator and the later public CLI have separate source hashes.

`catalog_parallel_plots.py --catalog ... --output ...` reads saved catalogues
only. It exports a per-network coverage table and CPU-only figures, keeping
incomplete coverage visible. These heterogeneous CPU measurements cannot be
paired with the original nominal-point GPU matrix for speedup claims.

## Matched GPU catalogue extension

`gpu_catalog.py` is a separate forward-only measurement stage. It derives a
new source snapshot from the external CPU catalogue, checks every declared
original file, and appends its GPU/oracle modules. The frozen numerical core
and the original three batch-harness modules are not replaced. A real
`gpu-source.zip` and manifest record the derived source; its archive hash is
passed explicitly to provenance recording, so output outside a Git checkout
does not depend on `git rev-parse`. Each batch
uses its own GPU process; no existing CPU pool or CPU timing is repeated.

```bash
.venv/bin/python -m benchmarks.case_study_2.gpu_catalog \
  --cpu-catalog benchmarks/case_study_2/results/2026-11-16-external-catalog-v2/catalog.json \
  --output /tmp/cs2-matched-gpu --gpu 0 --host-cpus 100-110 \
  --batch-sizes 1 100 --repeats 5
```

Run this stage only when the separately measured persistent CPU campaign has
released its compute allocation. The default batches cover the catalogue's
first pass; request `--batch-sizes 1 10 50 100 300 500 1000` for the full
scaling grid. Smaller batches use the exact seeded scenario prefix.

The separate CPU-KLU oracle uses complete networks in bounded validation
chunks. Its time and throughput are not benchmark measurements. GPU records
separate lowering/compilation, first execution, warm-up, transfers, and five
complete-output synchronized calls. Agreement is checked for every scenario
in every timed repetition. Active-node and all-node voltage differences are
both retained. CPU/GPU ratios require a measured CPU point, matching source
and inputs, and successful numerical agreement; missing or failed oracles
leave ratios unavailable rather than relabeling GPU timing as validated.
The CPU model must match the actual GPU host by default. A comparison across
different hosts requires an explicit `--expected-cpu-model`. The declared
`--reference prepared` or `--reference public` must also match the saved CPU
arm. Each comparison retains CPU model, platform, affinity, reference mode,
worker start method, GPU model and host affinity in its series identity.
Old records without a start-method field may use a verified frozen source's
unconditional `spawn` declaration; its source hash and inferred origin are
recorded. Compact records require recorded worker metadata. Missing identity
fields leave the speedup null. Saved reports and input hashes anchor the
checked lineage used by the timing join.

Compact cases additionally require an explicitly named clean canonical
dataset with a saved oracle, for example
`--prepared-oracle ieee8500_multi_100 /tmp/sageflex-compact-100-canonical`.
Its factory, nominal loads, independent multipliers, node ordering, source
and data hashes are checked. Resource-probe inputs that already contain
jitter are not canonical datasets. The original CPU-v2 catalogue's three
compact placeholders stay explicitly unmeasured until such a dataset is
supplied. GPU failures, nonconvergence, and configured time-budget outcomes
remain separate per-batch records; batches are never silently reduced.
If more CPU results finish after a GPU point was recorded, rerun the same
catalogue command with `--summarize-only`. It verifies the saved inputs and
provenance again and writes `comparison.json` without executing any solver or
changing the original measurements.
