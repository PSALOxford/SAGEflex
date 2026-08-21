# Power-flow solver performance

SAGEflex keeps portable JAX-native solvers as the defaults and offers
SpineAX/cuDSS as an explicit CUDA 13 alternative. Solver choice is part of the
experiment configuration and run provenance; SAGEflex never switches methods
automatically.

```{tip}
**Recommended for transmission Newton--Raphson on compatible NVIDIA GPUs.**

On Linux with CUDA 13 and a Turing-or-newer NVIDIA GPU, start with
`transmission_linear_solver="spineax_cudss"`. In the retained RTX PRO 5000
campaign, cuDSS was **7.70x--12.70x faster for every measured transmission
forward solve**. Where both adjoints were valid, it was **8.38x--41.09x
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

```{caution}
Do not transfer the transmission recommendation blindly to distribution
feeders. At 300 parallel solves, sparse-Y cuDSS was faster on EULV and IEEE123,
but the default dense-Z path remained faster on IEEE13. Sparse Y greatly
reduced stored matrix size, but cuDSS increased total process GPU memory in
all three measurements.
```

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
repetitions. Every forward residual was below `2.0e-12`.

The complete protocol, reproduction command, and 26 machine-readable records
are maintained in
[`benchmarks/numerics/spineax`](https://github.com/PSALOxford/SAGEflex/tree/main/benchmarks/numerics/spineax).
Treat the results as solver-selection evidence for similar hardware and
shapes, not as a universal convergence or speed guarantee.

See {doc}`../reference/networks` for solver applicability and
{doc}`methodology` for the general benchmark contract.
