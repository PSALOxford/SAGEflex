# Power-flow solver performance

In the paper’s batched forward tests, **native JAX outperformed cuDSS
on average** for both distribution and transmission networks. Some
individual cases were faster with cuDSS.

## Batched forward solves

Each batch uses the same topology with different load multipliers. Both
GPU backends solve the same scenarios. Timing starts after warmup and
ends when the outputs are ready on the device. The comparison uses the
geometric mean of the per-network speedups for converged cases.

:::{figure} /_static/paper/sparse-ac-power-flow.png
:width: 100%
:class: sf-paper
:alt: Per-instance solution times by network size for distribution and transmission grids, with single and batched inputs.

The lower panels compare batches. The upper panels show individual
solves. The CPU references are OpenDSS for distribution and pandapower
for transmission. Lines connect fully converged cases.
:::

The paper measured the GPU runs on NVIDIA hardware. The comparison
does not predict timings on other JAX backends or the cost of an
implicit gradient. The [experiment code](https://github.com/PSALOxford/SAGEflex/tree/main/demonstration_projects/case_study_2)
measures forward solves, gradients and gradient accuracy separately.

## Direct solvers

The default `native_lu` uses [native JAX](../concepts/sparse-power-flow.md)
for both the forward solve and the adjoint. It needs no CUDA-specific
solver library. `spineax_cudss` calls cuDSS on NVIDIA hardware.
`sparsax_klu` uses KLU on CPU. [Choose the backend explicitly](../how-to/solve-power-flow.md);
the hardware does not change the solver setting.

## Indirect solvers: prototype limitations

`native_gmres` and `native_bicgstab` are optional Krylov prototypes.
They offer iterative linear solves, but the current implementation is not
a fast alternative to native direct. In the paper's forward transmission
table, GMRES was slower in every comparison where both native methods
converged on all inputs. That table does not compare backward passes.

Better preconditioning is needed before recommending the indirect path for
performance. This is a development direction, not a measured improvement
or a claim that direct methods are faster for every possible system.
Do not confuse Krylov linear solves with the nonlinear Z-bus iteration:
the explicit-Z distribution forward path applies a stored dense inverse.

Native Krylov adjoints default to a relative tolerance of `1e-2` and
diagonal regularization of `1e-5`. These approximate gradients need their
own accuracy checks. The defaults do not regularize native direct adjoints.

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

The [archived comparison](https://github.com/PSALOxford/SAGEflex/tree/main/tests/benchmarks/numerics/spineax)
predates `native_lu`. It includes the original tables, inputs and
reproduction commands for cuDSS and earlier native solvers.

## Interpretation and reproduction

The archived measurements exclude compilation. The transmission tests
use a per-unit mismatch; the distribution tests use a current residual
in amperes. The archived case118 loader used bus voltage magnitudes
instead of generator setpoints for fixed PV voltages. The current loader
uses the generator setpoints. The old timings do not describe the corrected
operating point.

See {doc}`../reference/networks` for solver applicability and
{doc}`methodology` for the general benchmark contract.
