# Differentiable sparse AC power flow

How much does a change in demand affect substation imports? SAGEflex
solves the AC equations and differentiates the solution with respect to
the inputs. You can use the solver without a training run or a dataset.

The default sparse direct solver, `native_lu`, uses native JAX operations.
It has no CUDA or cuDSS dependency. JAX compiles the same equations for
the selected hardware. You do not need to change the solver settings when
you change backend.

## From a power flow to a sensitivity

Scale the active and reactive parts of each load together. Keep the wye
and delta connections separate. The derivative below measures the change
in feeder import in kW per unit change in the common load multiplier.

```python
import jax
from sageflex.networks import DistributionNetwork

grid = DistributionNetwork.create(network_name="ieee13")
wye_kVA = grid.feeder.base_sw / 1000
delta_kVA = grid.feeder.base_sd / 1000

def feeder_import(scale):
    flow = grid.solve_pf(
        wye_load_kVA=wye_kVA * scale,
        delta_load_kVA=delta_kVA * scale,
    )
    return flow.substation_p_kW

power_kW, sensitivity = jax.value_and_grad(feeder_import)(1.0)
print(power_kW, sensitivity)
```

Check `grid.solve_pf().status.converged` at the base operating point.
For a batch of load multipliers, apply `jax.vmap` to the same function.
[Tutorial 5](../tutorials/5_standalone_power_flow.ipynb) shows how to batch
both forward solves and gradients for distribution and transmission grids.

## What changes between iterations?

| Network | Forward method | What the solver can reuse |
| --- | --- | --- |
| Unbalanced distribution | Z-bus updates the load currents at the latest voltages. | With fixed admittances, the linear system has the same matrix at each step. The solver can reuse its factors. |
| Balanced transmission | Newton–Raphson updates the voltage angles and PQ bus magnitudes from the power mismatch. | The default start can reuse the first Jacobian factors across injections. Later steps reuse the sparsity pattern and update the coefficients. |

The native solver partitions a sparse system into local interiors $I$
and a shared boundary $B$. Eliminating the interior variables gives the
smaller boundary system with matrix

$$
S=A_{BB}-A_{BI}A_{II}^{-1}A_{IB}.
$$

The inverse denotes a solve. Independent blocks can run in parallel.
After solving the boundary system, the solver recovers the interior
variables. For large systems this avoids a full dense matrix in the
repeated solve. Small systems can use a single dense block.

The four native solves use the same elimination and back substitution
steps. A global update adds each block's contribution to the remaining
equations. In multifrontal assembly, each block passes its contribution
to its parent in the elimination tree. The [network reference](../reference/networks.md)
describes when the solver can reuse a plan or its numerical factors.

## How the reverse pass works

Let $F(x,u)=0$ denote the power flow equations, with voltage variables $x$
and inputs $u$. At a converged solution with a nonsingular Jacobian,
the implicit function theorem gives a local derivative. For a scalar
objective $c(x,u)$, the reverse pass solves one adjoint system:

$$
F_x^\top\lambda=\nabla_x c,\qquad
\frac{\mathrm d c}{\mathrm d u}=\nabla_u c-F_u^\top\lambda.
$$

The adjoint uses the Jacobian of the full equations at the solution.
For a feeder, this includes the dependence of load currents on voltage.
The reverse pass does not need a tape of every nonlinear iteration.
The derivative assumes a fixed topology and operating regime.

## Hardware and precision

The native implementation targets JAX backends, including CPUs, AMD GPUs
through ROCm, NVIDIA GPUs through CUDA and Google TPUs. See the
[installation options](../installation.md#choose-a-backend).

Constructing an AC network enables JAX x64. The solver uses `float64`
and `complex128` internally. On TPU, [XLA emulates double precision](https://docs.jax.dev/en/latest/accuracy.html#float64-on-tpu).
Rounding and range can differ from hardware double precision. Check
convergence and sensitivities on your target backend before comparing runs.

## When to change solver

Start with `native_lu`. In the paper’s batched forward tests, it
outperformed the SAGEflex cuDSS backend on average for both network
families. Some networks favoured cuDSS. If timing matters, measure
your own network, batch size and gradient workload.

Use `sparsax_klu` to test KLU on CPU or `spineax_cudss` to test cuDSS
on a supported NVIDIA GPU. The indirect Krylov solvers are prototypes.
They need better preconditioning to compete with the native direct solver
on the tested transmission cases.

[Inputs and solver settings](../how-to/solve-power-flow.md) ·
[Network reference](../reference/networks.md) ·
[Benchmark protocol and results](../reproducibility/power-flow-solvers.md)
