# Power-flow solver performance

SAGEflex keeps portable JAX-native solvers as the defaults and offers
SpineAX/cuDSS as an explicit CUDA 13 alternative and sparsax KLU as an included
CPU sparse-direct backend (`sparsax_klu` setting).
Use {doc}`../how-to/solve-power-flow` for the executable CPU workflow and
{doc}`network-coverage` for current CPU measurements. Solver choice is part of the
experiment configuration and run provenance; SAGEflex never switches methods
automatically.

For the current standalone comparisons with OpenDSS and pandapower, see
{doc}`network-coverage`. The historical native-versus-cuDSS measurements below
have a different boundary and are not replacements for those comparisons.

The all-options matrix there also tests `native_bicgstab`. It can be faster
than cuDSS for forward-only transmission solves on the smaller measured
cases, although cuDSS was faster for valid derivatives and passed the
case300 derivative check. The recommendation is not a claim that cuDSS wins
every forward-only comparison.

```{tip}
**Recommended for transmission Newton--Raphson on compatible NVIDIA GPUs.**

On Linux with CUDA 13 and a Turing-or-newer NVIDIA GPU, start with
`transmission_linear_solver="spineax_cudss"`. In the retained RTX PRO 5000
campaign, cuDSS was **6.00x--8.04x faster for every measured transmission
forward solve**. Where both adjoints were valid, it was **7.39x--52.76x
faster for the gradient**. The native case300 adjoint failed its residual
check at the measured points, while the cuDSS adjoint remained finite.

Use `native_gmres` when portability across CPU, TPU, CUDA 12, or non-NVIDIA
hardware matters. cuDSS carries one factor per parallel environment, so check
the exact training batch against available GPU memory.
```

Select the recommended transmission path in the environment parameters:

```python
from sageflex.envs.trans_distnet_env import EnvironmentParameters

environment_parameters = EnvironmentParameters(
    transmission_linear_solver="spineax_cudss",
)
```

Install the optional solver on a compatible machine:

```bash
uv sync --dev --extra cuda13-spineax
```

## Skipped environment-gradient rows

GradMA/GradMAP report `invalid_environment_gradient_fraction` when a rollout
row has a failed forward solve or non-finite action gradients. The training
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
`distribution_derivative="implicit"`. Keep the CUDA 13 extra above and measure
memory at your intended batch size.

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

```{caution}
Do not transfer the transmission recommendation blindly to distribution
feeders. At 300 parallel solves, sparse-Y cuDSS was faster on EULV and IEEE123,
but the default dense-Z path remained faster on IEEE13. Sparse Y greatly
reduced stored matrix size, but cuDSS increased total process GPU memory in
all three measurements.
```

Memory scopes matter: `static_matrix_bytes` in the benchmark is the retained
device-side Z or sparse-Y storage, **not** total GPU memory. New measurements
also report `host_dense_impedance_bytes` for CPU `Z`/`Znet`. Implicit-Zbus now
releases its build-only Z after sensitivity setup and does not construct Znet.
It still constructs dense Y and a temporary Z for that setup, so this is not
a claim of entirely sparse build-time or peak CPU memory. Historical JSON is
unchanged; its old `retains_dense_z` flag did not inspect host Znet.

## Retained measurements

The tables below are included from the benchmark record next to the raw JSON,
so the documentation and repository evidence have one maintained source.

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
