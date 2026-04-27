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

## Configuration

Experiments are configured via plain Python files in [`conf/`](./conf/). Each file exposes a `config` dict with all hyperparameters, environment topology, and agent device specs. Two configs are provided out of the box:

| Config file | Algorithm | Environment |
|---|---|---|
| `conf/ippo_hems.py` | IPPO | HEMS (grouped households, substation constraint) |
| `conf/primal_dual_mappo_het_ieee13.py` | Primal-Dual MAPPO | IEEE-13 distribution network, 3 heterogeneous agents |

Key fields in every config:

```python
config = dict(
    algorithm="ippo",            # "ippo" or "primal_dual_marl"
    network_name="hems",         # environment selector
    action_type="discrete",      # "discrete" or "continuous"
    action_nbins=5,              # bins per action (discrete only)
    data_size=396,               # total days in dataset
    test_prop=31 / 396,          # fraction held out for evaluation
    agent_configs=[...],         # per-agent device specifications
    # ... PPO / Lagrangian hyperparameters
)
```

## Training

```bash
uv run src/train.py --config conf/ippo_hems.py
```

Training prints a progress line every `print_every` updates, e.g.:

```
Algorithm: ippo | Network: hems | Agents: 3
JIT compilation: 8.21s
Step  10/600 | Cost: 241.33 | soc_step=0.142 | ... | Loss: 0.021
Step  20/600 | Cost: 198.57 | soc_step=0.089 | ... | Loss: 0.018
...
Model saved to outputs/rl/checkpoints/rl_ippo_discrete_hems_...msgpack
```

Outputs are written under `outputs/rl/`:

```
outputs/rl/
  checkpoints/   ← saved model (.msgpack)
  figures/       ← training curves (.png)
  results/       ← evaluation CSVs and JSON summaries
```

## Evaluation

### Trained policy

```bash
uv run src/test.py --config conf/ippo_hems.py
```

The checkpoint path is auto-derived from the config. To specify one explicitly:

```bash
uv run src/test.py --config conf/ippo_hems.py --model outputs/rl/checkpoints/<stem>.msgpack
```

### Random policy baseline

```bash
uv run src/test.py --config conf/ippo_hems.py --force_random_policy
```

Uses randomly-initialised network weights instead of loading a checkpoint. Outputs are saved with a `random_` prefix so they do not overwrite trained-policy results. Useful for sanity-checking that the trained policy meaningfully outperforms chance.

### Evaluation output

Both modes print a summary and save results to `outputs/rl/results/`:

```
Evaluation summary | substationFreq: 0.12 | substationMag: 0.03 | EndFreq: 0.06 | EndMag: 0.01 | MeanDailyCost: 312.4
```

A rollout plot for a specific test day is saved to `outputs/rl/figures/` (skipped if `num_agents > 10`):

```bash
uv run src/test.py --config conf/ippo_hems.py --data-idx 5
```

## Project Structure

```
conf/                          Python config files
src/
  train.py                     Training entry point
  test.py                      Evaluation entry point
  sageflex/
    algorithms/
      ippo.py                  Independent PPO trainer
      primal_dual_marl.py      Primal-Dual MARL trainer
      config.py                BaseTrainingConfig and shared fields
      util.py                  Shared JAX utilities (GAE, Gaussian helpers, etc.)
    envs/
      distnet_env.py           Distribution network environment (IEEE-13, etc.)
      hems.py                  HEMS grouped-household environment
      env_base.py              Base environment class
      env_blocks.py            Device blocks (battery, heat pump, generator)
      registry.py              Environment registry (@register_env)
      interface.py             Environment interface validation
    utils/
      config_loader.py         Python config file loader
      artifacts.py             Checkpoint save/load helpers
      evaluate_consecutive_days.py  Multi-day evaluation with state carry-over
    viz/
      rollout_viz_tools.py     Rollout plotting
      training_curves.py       Training curve plotting
outputs/                       Generated training and evaluation outputs
tests/                         pytest test suite
pyproject.toml                 Project and dependency specification
environment.yml                Conda environment specification
```

## Development

### Pre-commit

```shell
uv tool install pre-commit
pre-commit install
```

Every subsequent `git commit` will be checked against [.pre-commit-config.yaml](.pre-commit-config.yaml).

### Running tests

```shell
uv sync --dev
uv run pytest -vv
```

Using conda:
```shell
conda activate sageflex
pytest -vv
```
