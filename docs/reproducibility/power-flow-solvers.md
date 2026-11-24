# Power-flow solver performance

## Default: JAX native direct

SAGEflex defaults to `native_lu` for forward power flow and implicit gradients
on CPU and GPU backends with FP64 support. Distribution uses sparse Y
(`implicit_zbus`), and transmission uses direct Newton and adjoint solves.
The selected backend is recorded in run provenance; hardware does not change it.

SpineAX/cuDSS (`spineax_cudss`) is an optional CUDA 13 direct backend.
sparsax KLU (`sparsax_klu`) is an included CPU direct backend.
See {doc}`../how-to/solve-power-flow` for examples of all three.

## Indirect solvers: prototype limitations

`native_gmres` and `native_bicgstab` are optional Krylov prototypes.
They offer iterative linear solves, but the current implementation is not
a fast alternative to native direct. In the paper's forward transmission
table, GMRES is slower in all 39 network/batch pairs where both native GPU
methods fully converge. Native direct is 2.28–146.79 times faster on those
measured workloads. The paper's joint forward/reverse table does not include
Krylov timings, so these ratios do not establish backward speedups.

Better preconditioning is needed before recommending the indirect path for
performance. This is a development direction, not a measured improvement
or a claim that direct methods are faster for every possible system.
Do not confuse Krylov linear solves with the nonlinear Z-bus iteration:
the explicit-Z distribution forward path applies a stored dense inverse.

Native Krylov adjoints default to a relative tolerance of `1e-2` and
diagonal regularization of `1e-5`. These approximate gradients need their
own accuracy checks. The defaults do not regularize native direct adjoints.

The retained measurements below predate the current native direct backend.
They compare cuDSS with earlier native paths, not with today's defaults.

## Skipped environment-gradient rows

GradMA/GradMAP report `rejected_environment_gradient_fraction` when a rollout
row has a failed forward solve or non-finite action gradients. Separately,
`invalid_environment_gradient_fraction` reports raw NaN/Inf adjoint components
before clearing; those rollouts are not necessarily rejected. The training
shell warns once per call about partial rejection; later fractions remain in
the saved metrics. If **all rows in a training chunk are rejected** (allowing
for float32 reduction roundoff), it emits
a separate `CRITICAL WARNING` to stderr, including the affected update range,
even if a partial-rejection warning appeared earlier. It also repeats a short
reminder at the end of the run segment. That chunk had no usable environment
gradient: completing the run is not evidence of successful learning.

Training continues and preserves diagnostics and checkpoints. No solver is
changed automatically. Inspect the saved rejection fractions, solver results,
and policy changes before interpreting the experiment.

cuDSS is a direct sparse solver and can improve robustness when an iterative
linear solve fails. On supported NVIDIA hardware, consider
`transmission_linear_solver="spineax_cudss"`; distribution requires both
`distribution_power_flow="implicit_zbus"` and
`distribution_linear_solver="spineax_cudss"`, with
`distribution_derivative="implicit"`. Install the `cuda13-spineax` extra as
described in {doc}`../installation` and measure memory at your intended batch size.

For a complete opt-in coupled-network recipe, download
{download}`conf/trans_distnet/gradmap_cudss.py
<../../conf/trans_distnet/gradmap_cudss.py>`. It selects cuDSS for both networks,
with 500 parallel environments and 200 GradMAP updates. Initialize and verify
its `data_path` before training; the full comparison uses 365 daily episodes
at 15-minute resolution. This fixed-penalty recipe is NVIDIA-only, not a new
portable default or a feasible-control guarantee.

This recommendation is conditional: cuDSS does not guarantee nonlinear
power-flow convergence, finite gradients of custom equations, or feasible
operation. The combined metric alone does not identify the failure cause.
Retained solver benchmarks support the direct-solve option; they do not prove
that it eliminates every rejected row in a training run.

Memory scopes matter: `static_matrix_bytes` in the benchmark is the retained
device-side Z or sparse-Y storage, **not** total GPU memory. New measurements
also report `host_dense_impedance_bytes` for CPU `Z`/`Znet`. Implicit-Zbus now
releases its build-only Z after sensitivity setup and does not construct Znet.
It still constructs dense Y and a temporary Z for that setup, so this is not
a claim of entirely sparse build-time or peak CPU memory. Historical JSON is
unchanged; its old `retains_dense_z` flag did not inspect host Znet.

## Historical measurements

The tables use the benchmark record beside the raw JSON as their source.

```{include} ../../benchmarks/numerics/spineax/README.md
:start-after: "## Distribution Z-bus, 300 parallel solves"
:end-before: "## Reproduce"
```

## Interpretation and reproduction

These are steady-state production power-flow measurements after compilation,
not isolated sparse-matrix kernels or end-to-end training times. The retained
campaign used an NVIDIA RTX PRO 5000 Blackwell, CUDA 13, JAX/JAXLIB 0.11.0,
SpineAX 0.0.5, JAX x64, three warm-up calls, and the median of five timed
repetitions. Every forward residual was below the configured `1e-5`
tolerance **for the transmission cases**. The case300 transmission residual
was approximately `4.04e-6`; all other measured transmission cases were below
`5.6e-8`. Distribution reports use the separately recorded current-residual
tolerance in amperes (`1e-3 A` in this campaign), rather than the
transmission per-unit mismatch tolerance.

The complete protocol, reproduction command, and 26 machine-readable records
are maintained in
[`benchmarks/numerics/spineax`](https://github.com/PSALOxford/SAGEflex/tree/main/benchmarks/numerics/spineax).
Treat the results as solver-selection evidence for similar hardware and
shapes, not as a universal convergence or speed guarantee.

The archived case118 benchmark loader used `bus.VM` for fixed PV voltages.
The runtime loader now uses generator `VG`, matching standard PYPOWER case
semantics; five case118 PV setpoints differ. The historical timings above are
not new measurements of that corrected operating point.

See {doc}`../reference/networks` for solver applicability and
{doc}`methodology` for the general benchmark contract.
