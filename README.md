<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/_static/brand/sageflex-logo-dark.svg">
    <img src="docs/_static/brand/sageflex-logo-light.svg" alt="SAGEflex" width="640">
  </picture>
</p>

<p align="center">
  <strong>SAGEflex: A Platform for at Scale Agent-based Grid-Edge Flexibility</strong>
</p>

<p align="center">
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.12+-blue.svg" alt="Python 3.12+"></a>
  <a href="https://github.com/PSALOxford/SAGEflex/actions/workflows/tests.yml"><img src="https://github.com/PSALOxford/SAGEflex/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <img src="https://img.shields.io/badge/platform-Windows%20%7C%20macOS%20%7C%20Linux-blue" alt="Windows, macOS, and Linux">
</p>

SAGEflex uses JAX for multi-agent control of flexible devices connected to
electricity networks, with verified time-series data. Its built-in environments
support home energy management, distribution networks, and coupled
transmission-distribution studies.

## Train a million agents on a million-node network

**1,020,000 agents without parameter sharing · 1,024,206-node network with exact AC power flow · 4 GH200 GPUs · 2.26 hours**

SAGEflex trained GradMAP across **120 connected IEEE8500 distribution networks**,
with a separate policy for every battery, heat pump and generator: **0.17 B
trainable parameters**. The run completed **400 fresh updates and 6,400
episodes (614,400 environment steps)** on four NVIDIA GH200 GPUs.

Sixteen complete environments run in parallel, with 16 episodes per update.
Each environment retains all agents and the
full network. GPUs partition environments, not agents or network nodes.

![120 IEEE8500 distribution networks connected to a shared high-voltage bus, with a zoomed view of one network and its device placements](docs/_static/gallery/million_agents_topology.png)

*CS4 network topology. The distribution networks share one high-voltage bus. Rings are a drawing
layout, not electrical connections. Network geometry repeats; device capacities,
battery curves and placements are sampled independently for each distribution network.*

![Million-agent GradMAP training: GradMAP minus naive cost, voltage violations and terminal-state violations against environment steps and wall time](docs/_static/gallery/million_agents_training.png)

*CS4 training. Raw batches, without smoothing. Negative cost
differences favor GradMAP over the matched naive controller. The time axis
sums recorded update intervals (2.23 hours), including data reads and learner
updates. The full training loop takes 2.26 hours. Both exclude setup and
343.75 seconds of compilation/warmup; the plotted intervals also exclude checkpoint writes.*

Across all 31 held-out days, mean daily cost was **12.63% lower** and aggregate
normalized constraint violation **87.68% lower** than the naive controller.
This is one training seed on repeated network geometry; some network,
device and terminal violations remain.
[Measurement details and figure sources](docs/_static/gallery/million_agents.json)
· [Reproduce the experiment](benchmarks/PAPER.md#cs4-local-and-remote).

## GIF Illustration

| HEMS · 3 agents | IEEE13 · 10 agents |
| --- | --- |
| ![Trained HEMS dispatch](docs/_static/gallery/hems.gif) | ![Trained IEEE13 dispatch](docs/_static/gallery/ieee13.gif) |
| **IEEE123 · 60 agents** | **Case30 + 3 IEEE13 distribution networks · 9 agents** |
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

**GPU with CUDA 12 (Linux only):**

```bash
uv sync --dev --extra cuda12
```

**NVIDIA GPU with CUDA 13 and optional SpineAX/cuDSS (Linux only):**

```shell
uv sync --dev --extra cuda13-spineax
```

SpineAX requires a Turing-or-newer NVIDIA GPU. SAGEflex loads it only when you
select `spineax_cudss`. The default is JAX-native sparse direct `native_lu`
for both forward power flow and implicit gradients. This does not requires other dependencies, and, because it is JAX-native, it is more hardware-agnostic as JAX. Our JAX-native sparse direct solve has performance comparable to cuDSS.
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

For Python, follow the [quickstart](docs/quickstart.md#python-workflow).
Use `sageflex.init_data` to create the package and `sageflex.verify_data` to
check it. For the shell, use the commands below.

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

Choose a notebook in the [training matrix](docs/tutorials/index.md).
The [HEMS example](docs/tutorials/2_01_training_hems_ippo.ipynb) trains IPPO
on the three sites from Figure 4. It prepares its own profiles, selects a
policy on validation days and replays a test day.

For a smaller run, the [Python quickstart](docs/quickstart.py) uses
`conf/hems/ippo_quickstart.py` and the verified `data/hems` package:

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

## Documentation

| Topic | Use it to | Documentation |
| --- | --- | --- |
| Tutorials | Run training, heterogeneity, gradients and extension examples | [Tutorials and key features](docs/tutorials/index.md) |
| Functions | Look up parameters, shapes, units and return values | [Function reference](docs/reference/index.md) |
| Algorithms | Understand objectives, updates and hyperparameters | [Algorithms](docs/reference/algorithms.md) |
| Environments | Define agents, devices, observations and constraints | [Environments](docs/reference/environments.md) |
| Data | Prepare and reuse profiles | [Data reference](docs/reference/data.md) |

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
algorithm combinations. Experimental GradMA and GradMAP, with their
`prdl-gradma` and `prdl-gradmap` variants, differentiate through environment
physics. See the [algorithm reference](docs/reference/algorithms.md) for their
gradient requirements.

## Extend an experiment

- [Plot and verify the default data and HEDGE profiles](docs/tutorials/1_dataset.ipynb).
- [Train a feeder policy and replay its dispatch](docs/tutorials/2_08_training_distnet_gradmap.ipynb).
- [Tune MAPPO learning rates and minibatch sizes](docs/tutorials/3_tuning_distnet_mappo.ipynb).
- [Add a device, reward, constraint and learner](docs/tutorials/4_customisation.ipynb) in [project_demo](project_demo).
- [Solve and differentiate power flow](docs/tutorials/5_standalone_power_flow.ipynb) without training.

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
