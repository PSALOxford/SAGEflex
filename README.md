# SAGEflex

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![conda](https://github.com/PSALOxford/SAGEflex/actions/workflows/conda.yml/badge.svg)](https://github.com/PSALOxford/SAGEflex/actions/workflows/conda.yml)
[![tests](https://github.com/PSALOxford/SAGEflex/actions/workflows/tests.yml/badge.svg)](https://github.com/PSALOxford/SAGEflex/actions/workflows/tests.yml)
![platforms](https://img.shields.io/badge/platform-Windows%20%7C%20macOS%20%7C%20Linux-blue)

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

## Train and evaluate

All runtime data choices live in the Python experiment config. A config defines:

- `agent_configs`: the logical agents and their ordered concrete devices
- `profile_data`: one dataset directory containing `manifest.json`, plus a
  `shared` flag for every configured profile group
- `episode_length`: the number of timesteps in every episode
- `data_storage`: `auto`, `memory`, or `disk` for persistent compact `.npy`
  arrays built once from the manifest-backed CSV dataset

Run the included smoke experiment from the repository root:

```bash
uv run src/train.py --config conf/ippo_hems_smoke_2node.py
```

Evaluate it with a checkpoint or a random policy:

```bash
uv run src/test.py \
  --config conf/ippo_hems_smoke_2node.py \
  --model outputs/rl/checkpoints/<stem>.msgpack

uv run src/test.py \
  --config conf/ippo_hems_smoke_2node.py \
  --force_random_policy
```

The normal runners intentionally have no `--data-path`, validation-mode, data
generation, or provider-selection fallback. CSVs are checked strictly when the
provider is built, and Grain is the single episode iterator for every storage
mode.

Episode batches remain compact by profile group. Their signal leaves have
shape `(B, P_group, T)`, where `P_group` is the number of selected source
profiles retained for that group. With `shared=True`, one source profile is
stored once and mapped to all configured targets. Battery and generator
parameters stay entirely in `agent_configs`; they do not load time-series
data. Demand and solar are explicit non-controllable devices, while import and
export prices apply once at each logical agent's meter. Their datasets contain
unitless `[0, 1]` shapes; each block's required `peak_power_kW` converts the
gathered current value to physical power without expanding shared histories.

See the [training guide](docs/training.md) and
[dataset authoring guide](docs/tutorials/06_dataset_authoring.md). The bundled
files in `src/sageflex/data/envs/example_device_data/` are a complete example.

The older v0.1 artifact validator remains separate legacy tooling. The runtime
reads only the compact v0.2 profile manifest and does not fall back to the
legacy preprocessing pipeline.

## Development

See the [developer guide](docs/contributing.md). Optional long-running checks
are documented in [tests/manual/README.md](tests/manual/README.md).
