# Power-flow solver performance

At batch size 100, native JAX was faster than cuDSS on every matched
network on an NVIDIA RTX PRO 5000 Blackwell. At batch size 1, the
fastest solver depended on the network.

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

The CPU speedup compares the largest network in each family with one
CPU worker at batch 1 and 100 persistent workers at batch 100. The
cuDSS speedup is the geometric mean across all fully converged pairs.
A win means that native JAX took less time than cuDSS.

| Network family | Batch | Speedup over CPU | Speedup over cuDSS | Wins vs cuDSS |
| --- | ---: | ---: | ---: | ---: |
| Transmission | 1 | 115.97× | 1.13× | 22/26 |
| Transmission | 100 | 13.57× | 1.55× | 24/24 |
| Distribution | 1 | 141.84× | 1.33× | 47/48 |
| Distribution | 100 | 9.76× | 1.26× | 48/48 |

Against gpusim2grid with its default cuDSS backend, the geometric mean
speedups on transmission networks were 0.95× at batch 1 (11/26 wins)
and 1.66× at batch 100 (20/24 wins). The fixed-iteration comparison
gives gpusim2grid the required iteration count in advance.

At batch 100, adding the reverse pass increased native JAX forward time
by 15.6% on the 70,000-bus transmission network and 48.9% on the
853,503-node distribution network. The largest normalised difference
from the reference directional finite differences was 2.01 × 10⁻⁵.

### Timing protocol and measurements

For direct GPU solvers and gpusim2grid, each run used six warmups and
30 synchronised calls in varying solver order. CPU solvers, dense Z and
GMRES used one warmup and five timed calls. The GPU measurements exclude
compilation and input transfers.

We screened only fully converged batches. We excluded the joint solves
for ACTIVSg25k and ACTIVSg70k from screening because the earlier benchmark
used a different objective. Their current joint timings still enter the
gradient results.

1. If any comparable GPU median differed by more than 30% from the earlier
   measurement on the same hardware, we repeated both phases twice for
   that network and batch. Only IEEE123 at batch 1 needed 90 calls.
   Its initial cuDSS joint median fell from 3.535 to 2.392 ms (32.3%).
2. We compared the resulting native JAX medians with the earlier measurements
   separately for forward and joint solves. Differences above 5% in either
   direction selected 32 forward and 47 joint timings out of 288. For each,
   we alternated version order over five pairs of runs. The median of the
   150 new calls for the current version replaced the screening median.
   We retimed cuDSS on the same cases and both gpusim2grid backends for the
   selected transmission forward solves.

Download the {download}`timing selection <../../demonstration_projects/case_study_2/results/anchor/59fb7be/timing-selection.csv>`,
{download}`forward measurements <../../demonstration_projects/case_study_2/results/anchor/59fb7be/forward.csv>` and
{download}`joint measurements <../../demonstration_projects/case_study_2/results/anchor/59fb7be/joint.csv>`.
Times are in milliseconds per instance. To compare the sparse JAX solver,
match `native_direct_gpu` in the forward file with `native_gpu` in the joint
file. In the forward file, `native_gpu` identifies GMRES or dense Z.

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
references. The magnitude acceptance threshold is `2e-5` p.u.

The {download}`GPU voltage checks <../../demonstration_projects/case_study_2/results/anchor/59fb7be/phasors.csv>`
cover 100 scenarios on each of 27 transmission and 48 distribution
networks. Both solvers converged on the same 7,418 of 7,500 scenarios.
We also solved the first scenario separately at batch size 1.
Across converged pairs, the largest absolute complex voltage differences
were 8.26 × 10⁻¹² p.u. against pandapower and 2.63 × 10⁻⁸ p.u. against
OpenDSS.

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
