<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/_static/brand/sageflex-logo-dark.png">
    <img src="docs/_static/brand/sageflex-logo-light.png" alt="SAGEflex" width="680">
  </picture>
</p>

<p align="center">
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.12+-blue.svg" alt="Python 3.12+"></a>
  <a href="https://github.com/PSALOxford/SAGEflex/actions/workflows/conda.yml"><img src="https://github.com/PSALOxford/SAGEflex/actions/workflows/conda.yml/badge.svg" alt="Conda build"></a>
  <a href="https://github.com/PSALOxford/SAGEflex/actions/workflows/tests.yml"><img src="https://github.com/PSALOxford/SAGEflex/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <img src="https://img.shields.io/badge/platform-Windows%20%7C%20macOS%20%7C%20Linux-blue" alt="Windows, macOS, and Linux">
</p>

SAGEflex is a JAX multi-agent reinforcement learning platform for coordinating
grid-edge flexibility resources such as batteries, heat pumps, and generators.

## Requirements

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) (recommended) or
  [conda](https://docs.conda.io/)

## Install

Clone the repository and enter its root directory:

```bash
git clone https://github.com/PSALOxford/SAGEflex
cd SAGEflex
```

Install for CPU:

```bash
uv sync --dev
```

Linux users can instead select a hardware extra:

```bash
uv sync --dev --extra cuda12
uv sync --dev --extra tpu
```

For conda:

```bash
conda env create -f environment.yml
conda activate sageflex
pip install -e .
```

JAX on Windows is experimental. GPU and TPU acceleration are supported only on
Linux.

> [!WARNING]
> Identical source, data, and seeds do not guarantee identical GPU training
> curves. XLA GPU autotuning and parallel reductions or scatter updates can
> change the float32 accumulation order, which leads to accumulated numerical difference. For strict repeatability, reproduce on CPU with `JAX_PLATFORMS=cpu uv run ...`. Enabling x64 alone is not a
> determinism switch. See [OpenXLA GPU determinism](https://openxla.org/xla/determinism).

## Train, evaluate, and inspect learning and dispatch

Initialize and verify the package named by the quickstart config, then run the
CPU workflow from the repository root:

```bash
uv run sageflex init-data --config conf/hems/ippo_quickstart.py
uv run sageflex verify-data data/hems --config conf/hems/ippo_quickstart.py
uv run --locked --no-dev python docs/quickstart.py
```

It trains a real IPPO policy, selects a checkpoint on validation episodes,
evaluates the selected policy on the untouched test split, and saves two
figures in the authoritative run directory. `learning.png` compares training,
validation selection, test cost, and constraint outcomes. The dispatch figure
shows device power, battery state, agent meter load, tariffs, and network
exchange in physical units. The equivalent Python workflow remains
deliberately small:

```python
import sageflex
from sageflex.viz import plot_run_costs

config = sageflex.load_config("conf/hems/ippo_quickstart.py")
result = sageflex.train(config)
sageflex.evaluate(result.run_dir)
plot_run_costs(result.run_dir)
sageflex.plot_dispatch(result.run_dir)
```

For an existing run, choose an evaluated seed and test episode explicitly:

```bash
sageflex evaluate runs/<run> --seeds 1001 1002 1003
sageflex plot-dispatch runs/<run> --seed 1001 --episode 0
```

Built-in policy-gradient and value-decomposition methods have explicit names:
`ippo`, `mappo`, `qmix`, `prdl-ippo`, `prdl-mappo`, and `prdl-qmix`. MAPPO
keeps every actor local and centralizes only the value function; QMIX mixes
local discrete Q values during training. Complete HEMS configs are included.
They all name the same reusable `data/hems` package, so initialization and
verification happen once rather than once per algorithm:

```bash
uv run sageflex train conf/hems/ippo_500.py
uv run sageflex train conf/hems/mappo_500.py
uv run sageflex train conf/hems/prdl_ippo_500.py
uv run sageflex train conf/hems/prdl_mappo_500.py
uv run sageflex train conf/hems/qmix.py
uv run sageflex train conf/hems/prdl_qmix.py
```

All six configs run 500 updates with remote tracking disabled. See
[Training](docs/training.md) for centralized critic inputs, exact-shape agent
batches, explicit parameter sharing, QMIX replay, and primal-dual
configuration. See [Experiment configs](conf/README.md) for the directory
layout.

Use `sageflex train conf/hems/ippo_smoke_2node.py` for the one-update
cross-platform smoke check rather than the learning demonstration, after
initializing and verifying its explicitly named package as shown above.

The run bundle contains the resolved config, portable dataset identity, source
and callable provenance, exact resumable checkpoints, inference-only policies,
and append-safe train/validation/test metrics. Resume an interrupted run with
the original config and the same directory:

```bash
sageflex train conf/hems/ippo_smoke_2node.py --resume runs/<run>
```

Direct environment loops use SAGEflex's functional `EnvState + TimeStep`
protocol:

```python
state, time_step = env.reset(key, episode_step)
state, time_step = env.step(step_key, state, actions, next_episode_step)
```

`time_step.observations` and `time_step.rewards` are agent-keyed; its global
observation is stored once. `terminated` is a task-defined end, `truncated` is
the finite data horizon, and `discount` is zero for either boundary. `step`
never auto-resets. This is a pre-1.0 breaking replacement for the old
`(observations, state)`/five-value environment API.

When the `uv` environment is not activated, prefix CLI commands with
`uv run`, for example `uv run sageflex train ...`.

All runtime data choices live in the Python experiment config. A config defines:

- `agent_configs`: the logical agents and their ordered concrete devices
- `data_path`: the initialized package's subpath below repository `data/`
- `profile_data`: ownership-aware `shared`, `unique`, or
  `sample_with_replacement` assignments and a separate assignment seed
- `hours` and `dt`: the physical episode duration and timestep; SAGEflex
  derives `episode_length = hours / dt` once for runtime arrays
- `data_storage`: `auto`, `memory`, or `disk` for persistent compact `.npy`
  arrays built once from the manifest-backed CSV dataset

Prepare reusable data interactively with `sageflex init-data`, then run
`sageflex verify-data <directory>` after filling any custom CSV templates.
Interactive terminals show the SAGEflex logo, guided sections, inline input
errors, warning panels, and package/verification summary tables; redirected
commands retain stable plain-text output.
Every prompt includes a copyable example, finite questions list every option,
and verification finishes with an explicit passed/failed status banner.
Answering `no` to the first custom-data question selects all compatible
bundled defaults and skips the detailed agent/device/network menus.
With `--config`, `init-data` creates the directory explicitly named by that
config's top-level `data_path`; there is no implicit runtime dataset. Bundled CSV
directories are source material only and cannot be verified or trained on
directly.
Training requires the resulting content-bound certificate and rejects stale,
schema-incompatible, timestep-incompatible, or capacity-incompatible data
before JAX compilation. `data_path="hems"` always means the repository's
`data/hems`; absolute paths, a repeated `data/` prefix, and `..` are rejected.
Evaluation accepts `--data-path` only as a machine-local relocation of the
recorded dataset: its portable content identity must still match. CSVs are
checked strictly when the provider is built, and Grain is the single episode
iterator for every storage mode.

Episode batches remain compact by profile group. Their signal leaves have
shape `(B, P_group, T)`, where `P_group` is the number of selected source
profiles retained for that group. With `shared`, one source profile is stored
once and mapped to all configured targets. With replacement sampling, each
target receives one source ID once for the whole run, not once per episode.
Battery and generator
parameters stay entirely in `agent_configs`; they do not load time-series
data. Demand and solar are explicit non-controllable devices, while import and
export prices apply once at each logical agent's meter. Their datasets contain
unitless `[0, 1]` shapes; each block's required `peak_power_kW` converts the
gathered current value to physical power without expanding shared histories.

Device execution is driven by an explicit catalog. Configured blocks are
grouped into exact-size typed JAX batches, with passive batches executed before
controllable batches and the selected network; catalog order is preserved
inside each phase. Different static variants or dynamic-leaf shapes of one type
form separate batches, so the runtime does not pad devices into a universal
tensor. See the [custom environment
guide](docs/custom-environment.md#add-a-device-type) for the extension
contract.

Grid-control research normally uses a small `GridEnv` subclass. Its readable
methods expose state, actions, observations, network interpretation, costs,
constraints, rewards, termination, and transition in that order. Repeated
construction, batching, JIT, and validation machinery stays under
`sageflex.envs.tools`. The public `env.mapping` object exposes exact
agent/device index maps and action broadcasting, so a custom environment does
not rebuild ownership matrices or padded tensors. `EnvLogic` remains a
compatibility path for recorded callback configurations, not the preferred
authoring model for new work. See the [custom environment
guide](docs/custom-environment.md#read-and-modify-the-grid-rl-formulation) and
the executable [environment customization
tutorial](docs/tutorials/06_training_tutorial_3.ipynb).

See the [training guide](docs/training.md), [evaluation
guide](docs/evaluation.md), [sweeps and tracking
guide](docs/sweeps-and-tracking.md), and [dataset authoring
guide](docs/tutorials/06_dataset_authoring.md). The bundled files in
`src/sageflex/data/envs/example_device_data/` are source material consumed by
`init-data`, not a training-ready default.
For an executable walkthrough using your own CSV profiles, start with
[Tutorial 5: Bring Your Own Data](docs/tutorials/05_training_tutorial_2.ipynb).

The v0.1 artifact validator and preprocessing pipeline were removed. Current
runs accept only the compact v0.3 profile manifest; v0.2 data must add a
physical `time_axis.interval_seconds` and update `schema_version` to `0.3.0`
before use.

## Development

See the [developer guide](docs/contributing.md). Optional long-running checks
are documented in [tests/manual/README.md](tests/manual/README.md).
