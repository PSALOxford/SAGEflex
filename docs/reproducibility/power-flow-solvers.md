# Power-flow solver performance

We compare SAGEflex’s JAX-native solver with Numba-accelerated pandapower
for transmission networks and OpenDSS for distribution networks. The GPU
is an NVIDIA RTX PRO 5000 Blackwell. The CPU is an AMD EPYC 7453.

## Batched forward solves

Each batch contains 1 or 100 instances of the same network. All solvers
use the same load multipliers, sampled uniformly from [0.8, 1.2]. We divide
the median batch time by the batch size to obtain the time per instance.

:::{figure} /_static/paper/sparse-ac-power-flow.png
:width: 100%
:class: sf-paper
:alt: Per-instance solution times by network size for distribution and transmission grids, with single and batched inputs.

AC power flow time per instance for distribution networks (left) and
transmission networks (right). The batch contains one instance (top) or
100 (bottom). Lines connect fully converged cases in order of network size.
:::

CPU speedups refer to the 70,000-bus transmission network and the
853,503-node distribution network, with one CPU worker at batch size 1
and 100 persistent workers at batch size 100. Speedups over NVIDIA cuDSS
are geometric means across fully converged pairs. A win means that the
JAX-native solver took less time than cuDSS.

| Network family | Batch | Speedup over CPU | Speedup over cuDSS | Wins vs cuDSS |
| --- | ---: | ---: | ---: | ---: |
| Transmission | 1 | 115.97× | 1.13× | 22/26 |
| Transmission | 100 | 13.57× | 1.55× | 24/24 |
| Distribution | 1 | 141.84× | 1.33× | 47/48 |
| Distribution | 100 | 9.76× | 1.26× | 48/48 |

The geometric mean speedups over gpusim2grid 0.4.0 with its default cuDSS
backend are 0.95× at batch size 1 and 1.66× at batch size 100. For each
transmission network and batch size, we determined the required iteration
count in advance for gpusim2grid’s fixed-iteration mode.

## Sparse implicit differentiation

At batch size 100, backpropagation adds 15.6% and 48.9% to the forward
solve times on the 70,000-bus transmission network and the 853,503-node
distribution network, respectively. The largest normalised difference in
directional derivatives relative to finite differences from pandapower
and OpenDSS is 2.01 × 10⁻⁵.

## Timing protocol and measurements

For direct GPU solvers and gpusim2grid, each run used six warmups and
30 synchronised calls in varying solver order. CPU solvers, dense Z and
GMRES used one warmup and five timed calls. The GPU measurements exclude
compilation and input transfers.

We increased the number of timed calls to 90 for IEEE123 at batch size 1
and to 150 for 79 of 288 JAX-native GPU timings. We selected forward and
joint timings separately (32 forward and 47 joint).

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

The transmission reverse pass solves the transposed Newton system.
Implicit differentiation requires a converged forward solve.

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

For transmission networks, we also tested a JAX-native iterative GPU solver
that uses GMRES at each Newton iteration. GMRES is a Krylov method that
solves linear systems iteratively using matrix–vector products. In our tests,
this approach was slower than the sparse direct solver and did not always
converge.

## Skipped environment-gradient rows

GradMA and GradMAP report two diagnostics.

- `rejected_environment_gradient_fraction` is the fraction of rollout rows rejected
  because the forward solve failed or the action gradient was non-finite.
- `invalid_environment_gradient_fraction` measures non-finite adjoint
  components before clearing. Affected rows may still contribute.

If all rows in a training chunk are rejected, the learner has no usable
environment gradient for that chunk. Training continues with a warning.
Check the saved metrics before interpreting the learning curves.

See the [solver options](../reference/networks.md) or download the
{download}`GradMAP example with cuDSS <gradmap_cudss.py>` for a coupled network.
