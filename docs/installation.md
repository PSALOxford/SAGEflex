# Installation

Choose a JAX backend for your hardware. The [native sparse AC solver](concepts/sparse-power-flow.md)
uses the same interface on each backend. Only the optional cuDSS solver
requires an NVIDIA GPU.

## Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)

Install uv if it is not already available.

**Linux or macOS:**

```shell
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows (PowerShell):**

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

## Install SAGEflex

Clone the repository and move into it:

```shell
git clone https://github.com/PSALOxford/SAGEflex
cd SAGEflex
```

## Choose a backend

Use the matching option from the repository root.

| Target | Installation |
| --- | --- |
| CPU on Linux, macOS or Windows | `uv sync --dev` |
| NVIDIA GPU on Linux, native JAX | `uv sync --dev --extra cuda12` |
| NVIDIA GPU on Linux, with the optional cuDSS backend | `uv sync --dev --extra cuda13-spineax` |
| AMD GPU on Linux | Install the [AMD ROCm plugin for JAX](https://docs.jax.dev/en/latest/installation.html#amd-gpu-linux) in the project environment. |
| Google TPU on Linux | `uv sync --dev --extra tpu` |

The native solver has no CUDA dependency. The NVIDIA JAX backend uses
CUDA, the AMD backend uses ROCm, and Google TPUs use the TPU runtime.
Choose a backend that supports the operations and precision you need.
For AC power flow, see [precision on accelerators](concepts/sparse-power-flow.md#hardware-and-precision).

SpineAX requires a Turing-or-newer NVIDIA GPU. SAGEflex loads it only when you
select `spineax_cudss`. The default `native_lu` uses JAX sparse direct solves
for forward power flow and implicit gradients. If the hardware is unsupported
or the optional package is missing, network construction stops with an error
that explains the requirement.

```{note}
JAX on Windows is experimental. GPU and TPU acceleration are available only
on Linux.
```

## Optional packages

The bundled IEEE13 feeder and case14 transmission network work with the
standard installation. Add `--extra power-flow` to the same command for
PYPOWER cases and [pandapower imports](how-to/solve-power-flow.md).

The install provides the `sageflex` command. Run it through uv so it uses the
repository environment:

```shell
uv run sageflex --help
```

W&B mirroring is optional and is not imported by normal local runs. Install it
only for `tracking_mode="offline"` or `"online"` and later sync. Combine the
tracking extra with the hardware extra when needed:

```shell
uv sync --dev --extra tracking
```

## Next steps

Follow the {doc}`quickstart` to prepare data, train, evaluate, and plot on CPU.
Contributors should use
{doc}`contributing` for targeted tests and documentation builds.

```{toctree}
:maxdepth: 1
:hidden:

quickstart
Standalone power flow <how-to/solve-power-flow>
Training <training>
Evaluation and replay <evaluation>
Parameter sweeps <sweeps-and-tracking>
API status <api-stability>
Contributing <contributing>
```
