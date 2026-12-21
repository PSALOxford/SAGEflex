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

The [archived forward measurements](https://github.com/PSALOxford/SAGEflex/blob/main/demonstration_projects/case_study_2/results/anchor/ec4c6cd/comparison.json)
give the following ratios for the RTX PRO 5000 Blackwell. The CPU column
uses one worker at batch 1 and 100 persistent workers at batch 100. It
covers the largest network in each family. The cuDSS column uses the
geometric mean over all matched, fully converged networks.

| Network family | Batch | CPU time / native time | cuDSS time / native time | Matched networks |
| --- | ---: | ---: | ---: | ---: |
| Transmission | 1 | 117.23 | 1.16 | 26 |
| Transmission | 100 | 13.36 | 1.65 | 24 |
| Distribution | 1 | 152.21 | 1.35 | 48 |
| Distribution | 100 | 8.30 | 1.28 | 48 |

On the 70,000-bus transmission network and the 853,503-node distribution
network, respectively, the [joint solve](https://github.com/PSALOxford/SAGEflex/blob/main/demonstration_projects/case_study_2/results/anchor/ec4c6cd/gradient-comparison.json)
adds 15.4% and 48.9% to forward time at batch 100. Joint time includes
both the forward solve and the reverse pass. These percentages refer to
the two largest cases.

## Direct solvers

The default `native_lu` uses [native JAX](../concepts/sparse-power-flow.md)
for both the forward solve and the adjoint. It needs no CUDA-specific
solver library. `spineax_cudss` calls cuDSS on NVIDIA hardware.
`sparsax_klu` uses KLU on CPU. [Choose the backend explicitly](../how-to/solve-power-flow.md);
the hardware does not change the solver setting.

### Reading solver diagnostics

`status.residual` describes the nonlinear forward problem. For transmission,
it is the maximum absolute active or reactive mismatch in pu. The CS2
protocol uses `1e-8` pu. For the three-phase sparse admittance model,
the solver compares sums of absolute complex voltage and current changes
with `1e-3` V and `1e-3` A. The final current check also includes the
largest absolute Kirchhoff current law (KCL) mismatch. The compact
IEEE8500 model checks the maximum complex voltage change in pu and
a row-scaled KCL mismatch, both at `1e-8`. Compare convergence flags
within a model. The residual scalars use different units across models.

The native direct solver also checks restricted-pivot linear solutions.
The row test compares each residual with `1e-11` times the sum of the
absolute matrix-vector terms and the absolute right-hand side. An
inconclusive test can lead to refinement or wider pivoting. Dense and
fully pivoted paths can return directly. This internal decision does
not certify every final adjoint or set the nonlinear stopping tolerance.

The transmission reverse pass solves the transposed Newton system.
The three-phase sparse model and the native compact model use KCL
coordinates. Compact KLU and cuDSS still transform the KCL adjoint to
the fixed-point residual coordinates. Removing that transformation alone
would change the differentiated equation. A failed nonlinear solve
invalidates the implicit gradient. For a converged solve, check adjoint
diagnostics and compare sensitivities independently.

The [CS2 accuracy command](https://github.com/PSALOxford/SAGEflex/tree/main/demonstration_projects/case_study_2#check-complex-voltages-and-gradients)
compares complex phasors, wrapped angles and magnitudes with independent
references. The paper uses `2e-5` pu as its magnitude acceptance threshold. Actual errors depend on the case and inputs.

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
{download}`docs/reproducibility/gradmap_cudss.py
<gradmap_cudss.py>`. It selects cuDSS for both networks,
with 500 parallel environments and 200 GradMAP updates. Initialize and verify
its `data_path` before training; the full comparison uses 365 daily episodes
at 15-minute resolution. This fixed-penalty recipe is NVIDIA-only, not a new
portable default or a feasible-control guarantee.

This recommendation is conditional: cuDSS does not guarantee nonlinear
power-flow convergence, finite gradients of custom equations, or feasible
operation. The combined metric alone does not identify the failure cause.

See {doc}`../reference/networks` for solver applicability and
{doc}`methodology` for the general benchmark contract.
