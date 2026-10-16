<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/_static/brand/sageflex-logo-dark.svg">
    <img src="docs/_static/brand/sageflex-logo-light.svg" alt="SAGEflex" width="640">
  </picture>
</p>

<p align="center">
  <strong>Scaling-up Agents-based Grid-Edge Flexibility</strong>
</p>

<p align="center">
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.12+-blue.svg" alt="Python 3.12+"></a>
  <a href="https://github.com/PSALOxford/SAGEflex/actions/workflows/tests.yml"><img src="https://github.com/PSALOxford/SAGEflex/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <img src="https://img.shields.io/badge/platform-Windows%20%7C%20macOS%20%7C%20Linux-blue" alt="Windows, macOS, and Linux">
</p>

SAGEflex combines flexible devices, electricity networks, verified time-series
data, and multi-agent learning in one experiment. Its built-in environments
support home energy management, distribution networks, and coupled
transmission-distribution studies.

### Trained policy dispatch

GradMAP on held-out profiles. Network examples use cuDSS; HEMS has no
power-flow solver. These single-seed examples illustrate dispatch, not safety
or algorithm superiority. [Configs, commands, and measurements](docs/reproducibility/policy-gallery.md).

| HEMS · 3 agents | IEEE13 · 10 agents |
| --- | --- |
| ![Trained HEMS dispatch](docs/_static/gallery/hems.gif) | ![Trained IEEE13 dispatch](docs/_static/gallery/ieee13.gif) |
| **IEEE123 · 60 agents** | **Case30 + 3 IEEE13 feeders · 9 agents** |
| ![Trained IEEE123 dispatch](docs/_static/gallery/ieee123.gif) | ![Trained transmission-distribution dispatch](docs/_static/gallery/transdistnet.gif) |

## Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)

## Installation

Install uv if it is not already available.

**Linux or macOS:**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows (PowerShell):**

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Clone the repository:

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

**NVIDIA GPU with CUDA 13 and optional SpineAX/cuDSS (Linux only):**

```shell
uv sync --dev --extra cuda13-spineax
```

SpineAX requires a Turing-or-newer NVIDIA GPU. SAGEflex loads it only when you
select `spineax_cudss`. It does not automatically replace the JAX-native GMRES
or BiCGSTAB solvers.

SpineAX can reduce solve and differentiation times, particularly for transmission
Newton–Raphson power flow and large distribution networks.
See the measured cases in [power-flow benchmarks](docs/reproducibility/power-flow-solvers.md).
If the hardware is unsupported or the optional package is missing, network
construction stops with an error message.

**TPU (Linux only):**

```bash
uv sync --dev --extra tpu
```

> [!NOTE]
> JAX on Windows is experimental. GPU and TPU acceleration are available only
> on Linux.

See the [installation guide](docs/installation.md) for optional tracking and
verification commands, or use the verified
[one-update CPU smoke quickstart](docs/quickstart.md).

## CPU smoke quickstart

Every experiment uses an initialized and verified data package. This first run
checks installation, saved files, evaluation, and plotting on a supported CPU.
It performs one learner update. Do not use this run to assess policy quality.

```bash
uv run sageflex init-data --config conf/hems/ippo_smoke_2node.py
uv run sageflex verify-data data/hems --config conf/hems/ippo_smoke_2node.py
JAX_PLATFORMS=cpu uv run sageflex train conf/hems/ippo_smoke_2node.py
# Training prints: Run bundle: runs/<run-id>
JAX_PLATFORMS=cpu uv run sageflex evaluate runs/<run-id> --seeds 1001 --max-episodes 1
JAX_PLATFORMS=cpu uv run sageflex plot-dispatch runs/<run-id> --seed 1001 --episode 0
```

For `init-data`, answer `24` hours, `15` minutes, `8` chronological episodes,
and `no` custom data. The interactive UI explains each answer before writing
anything. The smoke config requests agent, demand, solar, and heat-pump
profiles. The three-home GPU example reuses only the groups it needs.

Use the run directory as the experiment record. It contains the resolved
configuration, dataset and source identity, resumable checkpoints,
inference-only policies, metrics, and figures.

## Train an interpretable policy on GPU

The [GPU training tutorial](docs/tutorials/04_training_tutorial_1.ipynb)
contains retained output from a real three-home, 300-update run: learning and
validation selection, untouched test evaluation, and physical battery
dispatch. After installing the CUDA 12 extra and preparing the same `data/hems`
package, run its compact [Python implementation](docs/quickstart.py):

```bash
uv sync --dev --extra cuda12
uv run --locked --no-dev python docs/quickstart.py
```

Or run training, evaluation, and dispatch plotting separately:

```bash
uv run sageflex train conf/hems/ippo_quickstart.py
# Training prints: Run bundle: runs/<run-id>
uv run sageflex evaluate runs/<run-id> --seeds 101
uv run sageflex plot-dispatch runs/<run-id> --seed 101 --episode 0
```

This maintained example is a tutorial, not a benchmark or safety guarantee.
Soft constraint penalties influence learning, but they do not enforce hard
feasibility.

## What an experiment specifies

| Part | Explicit choice | Start here |
| --- | --- | --- |
| Environment | Agents, devices, network, episode duration, timestep | [Mental model](docs/concepts/mental-model.md) |
| Data | Package path and shared, sampled, or unique profile assignment | [Data reference](docs/reference/data.md) |
| Algorithm | Learner, model sizes, parameter sharing, and update budget | [Configuration reference](docs/reference/configuration.rst) |
| Evaluation | Held-out seeds, episodes, metrics, and dispatch view | [Run lifecycle](docs/how-to/lifecycle.md) |

`GridEnv` keeps researcher-authored state, observation, cost, constraint,
reward, and transition equations readable. Device batching, validation, and
JAX execution tools are separate from those equations.

## Built-in learners

SAGEflex includes IPPO, MAPPO, QMIX, and their primal-dual variants:
`prdl-ippo`, `prdl-mappo`, and `prdl-qmix`. Maintained HEMS examples use
500 updates for IPPO/MAPPO and 1000 for QMIX:

```bash
uv run sageflex train conf/hems/ippo_500.py
uv run sageflex train conf/hems/mappo_500.py
uv run sageflex train conf/hems/qmix.py
```

Use the corresponding `prdl_*` configs for constrained training, or
`conf/hems/ippo_smoke_2node.py` for a one-update cross-platform smoke check.
The [config guide](conf/README.md) lists the maintained environment and
algorithm combinations.

## Bring your own research idea

- Add or change grid-control equations with the [environment tutorial](docs/tutorials/06_training_tutorial_3.md).
- Add network physics with the [network block guide](docs/custom-network-block.md).
- Add a project-local learner with the [custom algorithm guide](docs/custom-algorithm.md) or the [formal MADDPG tutorial](docs/tutorials/10_custom_algorithm.md).
- Prepare reusable profiles with [Bring Your Own Data](docs/tutorials/05_training_tutorial_2.ipynb).

The [tutorial map](docs/tutorials/index.md) provides a gentler path through
devices, networks, training, data, and research extensions. Tutorial 3 includes
an executable [feeder rollout animation](docs/tutorials/03_distnet_tutorial.ipynb)
showing homes coupled at different distribution buses.

## Reproducibility note

> [!WARNING]
> Identical source, data, and seeds do not guarantee identical GPU training
> curves. XLA GPU autotuning and parallel reductions can change float32
> accumulation order. For a lower-variance diagnostic reference, reproduce on CPU with
> `JAX_PLATFORMS=cpu uv run ...`. Enabling x64 alone is not a determinism
> switch, and CPU execution is not a cross-platform bitwise guarantee. See
> [OpenXLA GPU determinism](https://openxla.org/xla/determinism).

SAGEflex keeps training-data order, validation selection, and held-out test
evaluation separate. Evaluation also checks the recorded source and portable
dataset identity before running.

## Development

See the [developer guide](docs/contributing.md) for focused tests, documentation
builds, and contribution boundaries. Optional long-running checks are listed
in [tests/manual/README.md](tests/manual/README.md).
