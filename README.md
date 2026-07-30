# SAGEflex

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![conda](https://github.com/PSALOxford/SAGEflex/actions/workflows/conda.yml/badge.svg)](https://github.com/PSALOxford/SAGEflex/actions/workflows/conda.yml)
[![tests](https://github.com/PSALOxford/SAGEflex/actions/workflows/tests.yml/badge.svg)](https://github.com/PSALOxford/SAGEflex/actions/workflows/tests.yml)
![platforms](https://img.shields.io/badge/platform-Windows%20%7C%20macOS%20%7C%20Linux-blue)

SAGEflex is a multi-agent reinforcement learning platform built on JAX, targeting the coordination of grid-edge flexibility resources (batteries, heat pumps, generators) at distribution network scale.

## Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) (recommended) or [conda](https://docs.conda.io/)

## Installation

### uv (Recommended)

**Linux or macOS:**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows (PowerShell):**
```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Clone and install:

```bash
git clone https://github.com/PSALOxford/SAGEflex
cd SAGEflex
```

**CPU (Windows / macOS / Linux):**
```bash
uv sync --dev
```

**GPU — CUDA 12 (Linux only):**
```bash
uv sync --dev --extra cuda12
```

**TPU (Linux only):**
```bash
uv sync --dev --extra tpu
```

> **Note:** JAX on Windows is experimental. GPU/TPU acceleration is only available on Linux.

### conda

```bash
git clone https://github.com/PSALOxford/SAGEflex
cd SAGEflex
conda env create -f environment.yml  # use environment-nogpu on macOS or if no GPU
conda activate sageflex
pip install -e .
```

## Configuration and training

[Configuration and training documentation](./docs/training.md)

The main HEMS example config defaults to `src/sageflex/data/envs/example_6_nodes_csv/`; `src/train.py` will generate that dataset on demand if it is missing. The 2-node dataset is reserved for `conf/*_smoke*.py`.

```bash
uv run src/train.py --config conf/ippo_hems_smoke_2node.py
```

See [training documentation](./docs/training.md) for more details on training with custom datasets, and troubleshooting tips.

## Development

[Developer documentation](./docs/contributing.md)

Optional long-running/manual checks are documented in
[tests/manual/README.md](./tests/manual/README.md).
