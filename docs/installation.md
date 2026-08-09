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

## Testing

Run the test suite with:

```shell
uv run pytest -vv
```

The test suite should pass without any errors -- if you encounter any errors, have a look at
https://github.com/PSALOxford/SAGEflex/issues to see if this is a known issue. Otherwise,
report a new issue with your OS, Python version, and the configuration files used along with
the error message obtained.

## Next steps

Run the CPU smoke experiment:

```shell
uv run sageflex init-data --config conf/hems/ippo_smoke_2node.py
uv run sageflex verify-data data/hems --config conf/hems/ippo_smoke_2node.py
uv run sageflex train conf/hems/ippo_smoke_2node.py
```

The command prints a run directory. Evaluate it with
`uv run sageflex evaluate runs/<run>`. See {doc}`training`, {doc}`evaluation`,
and {doc}`sweeps-and-tracking` for the full lifecycle.
