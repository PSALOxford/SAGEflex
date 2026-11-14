# Installation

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

Choose the installation that matches your hardware.

**CPU (Windows / macOS / Linux):**

```shell
uv sync --dev
```

**NVIDIA GPU with CUDA 12 (Linux only):**

```shell
uv sync --dev --extra cuda12
```

**NVIDIA GPU with CUDA 13 and optional SpineAX/cuDSS (Linux only):**

```shell
uv sync --dev --extra cuda13-spineax
```

SpineAX requires a Turing-or-newer NVIDIA GPU. SAGEflex loads it only when you
select `spineax_cudss`. It does not switch automatically between SpineAX and
the portable JAX-native GMRES or BiCGSTAB solvers. If the hardware is unsupported
or the optional package is missing, network construction stops with an error
that explains the requirement.

**Google TPU (Linux only):**

```shell
uv sync --dev --extra tpu
```

```{note}
JAX on Windows is experimental. GPU and TPU acceleration are available only
on Linux.
```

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
```
