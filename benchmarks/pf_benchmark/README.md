# Heterogeneous power-flow batches

Compare SAGEflex with persistent CPU processes over a range of batch sizes.
These are forward power-flow measurements, not training or gradient timings.
No agent configuration or profile dataset is required.

## Run

Install the benchmark dependencies (`uv sync --extra benchmarks`). For GPU
cuDSS, also select `--extra cuda13-spineax` on a compatible NVIDIA system.
Use `--no-sync` below to keep the selected environment.

```bash
# GPU0 versus one and eight OpenDSS processes, one thread per process.
CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --no-sync python \
  -m benchmarks.pf_benchmark.run distribution --case ieee13 \
  --solver spineax_cudss --power-flow implicit_zbus \
  --batch-sizes 1 10 50 100 300 1000 --workers 1 8 \
  --output /tmp/pf-benchmark/ieee13-cudss

# GPU0 versus prepared pandapower Newton kernels.
CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --no-sync python \
  -m benchmarks.pf_benchmark.run transmission --case case118 \
  --solver spineax_cudss --batch-sizes 1 10 50 100 300 500 1000 \
  --workers 1 8 --output /tmp/pf-benchmark/case118-cudss

# Small CPU check; no CUDA required.
JAX_PLATFORMS=cpu SPARSAX_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  uv run --no-sync python -m benchmarks.pf_benchmark.run transmission \
  --case case14 --solver sparsax_klu --batch-sizes 1 4 16 --workers 1 2 \
  --output /tmp/pf-benchmark/case14-cpu
```

Distribution supports the ABC wye/delta cases used by the
[existing catalog benchmark](../numerics/power_flow/README.md), including
`ieee13`, `ieee123` and `eulv_reduced`. The compact `ieee8500` family uses a
different representation and is not supported by this OpenDSS reference.
Transmission accepts fixed-PQ/PV/slack networks from `pandapower.networks`
through the current SAGEflex converter, for example `case14`, `case118` and
`case300`. Convergence is an outcome, not a promise for every case or sample.

Select `--reference public` to time public `pandapower.runpp`, including its
per-call conversion and result processing. The default `prepared` measures
`pandapower.newtonpf` with a retained Y-bus and flat initial voltages. Do not
combine the two into a single unlabeled pandapower result.

`--solver` accepts the current SAGEflex solvers: `native_gmres`,
`native_bicgstab`, `sparsax_klu` (CPU), or `spineax_cudss` (compatible NVIDIA
GPU). Distribution also accepts `--power-flow explicit_zbus`; its forward
pass uses dense Z, not the selected sparse solver. Implicit differentiation
remains enabled but is not exercised by this forward-only benchmark.

Without `--batch-sizes`, transmission uses 1, 10, 50, 100, 300, 500, 1000;
distribution adds 2000 and 5000. Choose smaller batches for large networks or
limited memory. Choose `--workers` to fit the CPU allocation; it counts
**processes, not threads**. Worker startup is reported separately.

## Protocol

- Each scenario and load receives an independent uniform multiplier in
  [0.8, 1.2]. That load's P and Q use the same multiplier, retaining its power
  factor. Distribution treats each nonzero wye/delta phase entry as one
  constant-PQ load. Transmission perturbs individual source `load` rows,
  then sums their contributions at buses; it does not perturb generation.
- The default seed is 0. A run generates the largest batch once; smaller
  batches use its prefix. CPU and JAX receive identical scenarios, as do
  every worker-count setting. `inputs.npz` saves the multipliers, and the
  report records their checksum. Reuse the seed and largest batch size when
  comparing backend runs.
- Models are prepared once. JAX inputs are placed on the device before
  timing. Each shape is compiled and executed once, followed by one extra
  warm-up by default. The complete `PowerFlowOutput` is synchronized.
  Numerical factor storage is reused; voltage solutions are not warm starts.
- Each spawned CPU process owns one initialized, warmed reference solver.
  Initialization and Numba compilation are outside steady-state timing.
  BLAS/OpenMP thread pools are limited to one per worker. Timed calls include
  load assignment, task dispatch, solving, voltage extraction, result return
  and concatenation. Each process resets to the same voltage initialization
  as the corresponding SAGEflex model.
- OpenDSS uses the same nodal admittance and constant-PQ loads, controls off.
  It is an **admittance-equivalent circuit**, not the original equipment DSS
  file. Distribution convergence tolerances differ by algorithm and are
  recorded. Transmission uses the same absolute P/Q residual tolerance
  (`--tolerance`, default 1e-8 pu) and cap (`--max-iterations`, default 100).
  In the checked pandapower 3.5.6 implementation, `newtonpf` compares its pu
  mismatch directly with the option named `tolerance_mva`; this benchmark
  passes the same numeric tolerance, without multiplying by baseMVA.
- All scenarios in every timed repetition must converge in both solvers and agree in voltage magnitude
  within `--voltage-tolerance` (default 2e-5 pu) before a timing ratio is
  reported. Nonconvergence or disagreement stays in the JSON and causes exit
  code 1. Failed comparisons are omitted from the scaling plot.
- The default is **one timed repetition**, not a statistical estimate.
  `--repeats 5` retains five raw timings and uses their median. GPU compilation,
  input transfer, voltage transfer and CPU pool setup have separate fields.
  CPU/JAX speedup compares CPU process wall time with device-resident JAX
  execution; it is not an end-to-end transfer-inclusive speedup.

## Outputs

The output directory contains:

- `results.json`: raw timings, throughput, convergence counts, maximum
  voltage error, valid timing ratios, numerical settings, hardware/software
  versions, source/network hashes and seeds.
- `inputs.npz`: exact dimensionless per-load multipliers.
- `scaling.png`: batch wall time and throughput versus batch size.

The earlier nominal-point, serial-CPU, gradient and solver-selection
campaigns remain in [numerics/power_flow](../numerics/power_flow/README.md).
Their scripts and historical results are unchanged; they answer different
questions from this heterogeneous, multiprocess batch comparison.
