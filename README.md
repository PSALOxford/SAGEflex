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
- `device_data`: one exact CSV `path` and `shared` flag per used device type
- `episode_length`: the number of timesteps in every episode
- `data_storage`: `auto`, `memory`, or `disk` for the provider's compact arrays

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

Episode batches remain compact by device type. Their signal leaves have shape
`(B, P_type, T)`, where `P_type` is the number of selected source profiles for
that type. With `shared=True`, one source profile is stored once and mapped to
all configured devices of that type. Heat-pump outdoor temperature is not
padded onto battery or generator histories.

See the [training guide](docs/training.md) and
[dataset authoring guide](docs/tutorials/06_dataset_authoring.md). The bundled
files in `src/sageflex/data/envs/example_device_data/` are a complete example.

The older manifest validator and manifest-based artifact pipeline remain as
legacy tooling. They are not an alternative input selected by `src/train.py`
or `src/test.py`, and the runtime does not fall back to them.

## Development

See the [developer guide](docs/contributing.md). Optional long-running checks
are documented in [tests/manual/README.md](tests/manual/README.md).
