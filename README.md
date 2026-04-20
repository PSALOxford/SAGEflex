# SAGEflex

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![conda](https://github.com/PSALOxford/SAGEflex/actions/workflows/conda.yml/badge.svg)](https://github.com/PSALOxford/SAGEflex/actions/workflows/conda.yml)
[![tests](https://github.com/PSALOxford/SAGEflex/actions/workflows/tests.yml/badge.svg)](https://github.com/PSALOxford/SAGEflex/actions/workflows/tests.yml)
![platforms](https://img.shields.io/badge/platform-Windows%20%7C%20macOS%20%7C%20Linux-blue)

SAGEflex is a multi-agent reinforcement learning project built on top of JaxMARL, focusing on the coordination of grid-edge flexibility across system scales.

## Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) (recommended) or [conda](https://docs.conda.io/)

## Installation

### uv (Recommended)

[uv](https://docs.astral.sh/uv/) is a fast Python package manager. Install it with:

**Linux or macOS:**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows (PowerShell):**
```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Then clone the repository and install dependencies:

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

> **Note:** JAX on Windows is experimental. CPU-only usage is supported but may have limitations. GPU/TPU acceleration is only available on Linux.

### conda

```bash
git clone https://github.com/PSALOxford/SAGEflex
cd SAGEflex
conda env create -f environment.yml  # use environment-nogpu on macOS or if no GPU
conda activate sageflex
pip install -e .
```

## Training

With uv, running a simple scenario with configuration names
in the [conf](./conf) folder.

```bash
uv run src/train.py --config-name ippo_ff_hems_c
```

This will log Weights & Biases (wandb) output to the terminal:
```
wandb:
wandb: Run history:
wandb:               actor_loss ▃▂▃▃▃▂▂▃▂▂▁▁▂▃▂▃▃▂▂▂▃▂▂▃▂▄▃▅█▅▂▃▄▃▃▂▅▄▃▃
wandb:              critic_loss ██▅▆▄▄▃▂▂▂▃▂▃▃▂▃▁▄▃▂▃▃▅▂▃▃▁▄▂▃▃▅▅▃▃▄▃▃▆▁
wandb:                  entropy ██▇▇▇▆▆▅▅▄▄▄▃▃▃▃▃▃▃▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▁▁▁▁▁
wandb:                    ratio ▆▇▅▅▆▆█▄█▄▇▅▆▅▆▅▆▃████▆▆▄▆█▆▆▅▄▇▄█▅▅▇▆▁▆
wandb:                   ratio0 ▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁
wandb:         returned_episode ▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁
wandb: returned_episode_lengths ▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁
wandb: returned_episode_returns ▂▁▁▂▁▃▅▅▆▆▆▇▇▇▇▇▇▇▇▇█▆▇▇▇▇▇█▇▇██▇▇█▇▇▇█▇
wandb:               total_loss ▆▂▃▃▁▃▅▃▃▂▄▃▃▄▂▆▅▅▆▄▅▆▄▄▄▃█▄▆▃▆▅▂▄▅▆▇▃▅▄
wandb:
wandb: Run summary:
wandb:               actor_loss 0.0011
wandb:              critic_loss 0.3185
wandb:                  entropy -2.0238
wandb:                    ratio 0.99981
wandb:                   ratio0 1
wandb:         returned_episode 0.02083
wandb: returned_episode_lengths 48
wandb: returned_episode_returns -0.14094
wandb:               total_loss 0.10096
wandb:
wandb: You can sync this run to the cloud by running:
wandb: wandb sync <repository root>/wandb/offline-run-20260329_191831-urkwha3i
wandb: Find logs at: ./wandb/offline-run-20260329_191831-urkwha3i/logs
```

If you have a
[Weights & Biases](https://wandb.com) account, you can set
it in config to visualise:

```yaml
# Weights & Biases (WandB) configuration
ENTITY: "foo"  # change to your account
PROJECT: "sageflex"
WANDB_MODE: "offline"  # set to 'online' if required
```

With a specific config:

```bash
uv run src/train.py --config-name ippo_ff_hems_c WANDB_MODE=offline
```

With conda (after `conda activate sageflex`):

```bash
python src/train.py --config-name config.yaml
```

Detailed documentation: [runner guide](/RUNNER_GUIDE.md)


## Project Structure

- `src/sageflex/` - Core SAGEflex package
- `tests/` - SAGEflex tests
- `conf/` - Hydra configuration files
- `outputs/` - Training outputs and results
- `pyproject.toml` - Project and dependency specification
- `environment.yml` - Conda environment specification

## Development

### Pre-commit

It is highly recommended to use `pre-commit` to ensure essential checks before
committing, such as removing extraneous whitespace, checking for Python
syntax errors, and blocking large file commits. First install pre-commit:

```shell
brew install pre-commit  # macOS
uv tool install pre-commit  # otherwise, generally works everywhere
```

Then:
```shell
pre-commit install  # installs the pre-commit git hooks
```

After this, every subsequent git commit will be checked against the rules
defined in [.pre-commit-config.yaml](.pre-commit-config.yaml).

### Running tests

Testing uses `pytest`, ensure you have all development dependencies installed:

```shell
uv sync --dev
uv run pytest -vv
```

Using conda:
```shell
conda activate sageflex  # or sageflex-nogpu
pytest -vv
```
